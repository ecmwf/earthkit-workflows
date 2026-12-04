# (C) Copyright 2025- ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

"""Runtime package management for worker processes.

Each worker runs in its own dedicated venv, created initially with earthkit-workflows
installed. PackagesEnv manages additional runtime pip installs into that venv as
requested by executed jobs.

The central challenge is that if a module is already imported in the process, a pip
install of a different version of that same module cannot take effect (the old version
stays loaded). PackagesEnv handles this in two ways:

1. Prevention: before calling pip, it pins already-imported modules to their current
   versions, and checks for spec conflicts up-front.
2. Detection: after pip completes, it verifies that no imported module ended up at a
   mismatched version.
"""

import importlib.metadata
import logging
import os
import os.path
import re
import subprocess
import sys
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Callable, Iterable, Iterator, Literal, Mapping, cast

import orjson
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name
from packaging.version import Version
from typing_extensions import Self

from cascade.low.exceptions import CascadeInternalError, CascadeUserError

logger = logging.getLogger(__name__)


_python_version = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"


class Commands:
    venv_command = lambda name: ["uv", "venv", "--python", _python_version, name]
    install_command = [
        "uv",
        "pip",
        "install",
        "--prerelease",
        "explicit",
    ]


@dataclass
class PostverifyIssue:
    """Coming from post-install check of installed modules"""

    dist_name: str
    desired_version: Version
    mod_issues: list[tuple[str, Version]]


@dataclass
class ResolutionIssue:
    """Coming from pip when receiving conflicting instructions"""

    because: str


class PkgInstallException(BaseException):
    issues: list[PostverifyIssue | ResolutionIssue]
    was_clean: bool

    def __init__(self, issues: list[PostverifyIssue | ResolutionIssue], was_clean: bool) -> None:
        self.issues = issues
        self.was_clean = was_clean

    def __str__(self) -> str:
        return f"failed to install correctly: {repr(self.issues)}, {self.was_clean=}"

    @classmethod
    def from_pip(cls, pip_stderr: str, was_clean: bool) -> Self | None:
        # TODO improve
        intro = "No solution found when resolving dependencies"
        pref = "Because "
        suff = ", we can conclude"
        if intro in pip_stderr and pref in pip_stderr:
            p1 = pip_stderr.split(pref, 1)[1]
            if suff in p1:
                l = ResolutionIssue(p1.split(suff, 1)[0])
                return cls([l], was_clean)
        return None


def run_command(command: list[str], checker: Callable[[subprocess.CompletedProcess], None]) -> subprocess.CompletedProcess:
    try:
        result = subprocess.run(command, check=False, capture_output=True, text=True)
    except FileNotFoundError as ex:
        # either badly deployed or code bug of calling bad command -> InternalError
        raise CascadeInternalError(f"command failure: {ex}", parent=ex) from ex
    checker(result)
    return result


def check_run_result(result: subprocess.CompletedProcess) -> None:
    if result.returncode != 0:
        msg = f"command failed with {result.returncode}. Stderr: {result.stderr}, Stdout: {result.stdout}, Args: {result.args}"
        logger.error(msg)
        raise CascadeInternalError(msg)


def check_install_result(result: subprocess.CompletedProcess, was_clean: bool) -> None:
    if result.returncode != 0:
        msg = f"command failed with {result.returncode}. Stderr: {result.stderr}, Stdout: {result.stdout}, Args: {result.args}"
        logger.error(msg)
        if "was not found in the package registry" in result.stderr:
            # presumably bad job env -> UserError
            raise CascadeUserError(msg)
        elif (ex := PkgInstallException.from_pip(result.stderr, was_clean)) is not None:
            # possibly conflict of user req with installed
            raise ex
        else:
            # no idea -> InternalError
            raise CascadeInternalError(msg)


class PackageTracker:
    """Tracks {dist_name: version} and the extras requested per dist, canonicalizing all names (PEP 503).

    Encapsulates the canonicalization so that callers can not forget it: every method accepts
    arbitrary spellings of the dist name. Iteration yields canonical names.

    Extras are tracked per dist, without distinguishing which module imported which extra
    (python has no such concept): once a dist is imported, all extras seen so far for it
    are considered active. Markers are not tracked: they are evaluated against the current
    interpreter, so an active marker is true always, and an inactive one is never installed.
    """

    def __init__(self, versions: Mapping[str, Version] | None = None) -> None:
        self._versions: dict[str, Version] = {}
        self._extras: dict[str, set[str]] = {}
        for name, version in (versions or {}).items():
            self.add(name, version)

    @classmethod
    def from_strs(cls, versions: Mapping[str, str]) -> Self:
        return cls({name: Version(version) for name, version in versions.items()})

    def add(self, name: str, version: Version) -> None:
        self._versions[canonicalize_name(name)] = version

    def update(self, other: Self) -> None:
        self._versions.update(other._versions)
        for name, extras in other._extras.items():
            self.add_extras(name, extras)

    def add_extras(self, name: str, extras: Iterable[str]) -> None:
        if extras:  # ty: ignore[truthiness-test-of-iterable]
            self._extras.setdefault(canonicalize_name(name), set()).update(canonicalize_name(e) for e in extras)

    def maybe_version(self, name: str) -> Version | None:
        return self._versions.get(canonicalize_name(name))

    def extras_of(self, name: str) -> frozenset[str]:
        return frozenset(self._extras.get(canonicalize_name(name), ()))

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and canonicalize_name(name) in self._versions

    def __iter__(self) -> Iterator[str]:
        return iter(self._versions)

    def __len__(self) -> int:
        return len(self._versions)

    def items(self) -> Iterable[tuple[str, Version]]:
        return self._versions.items()

    def __eq__(self, other: object) -> bool:
        return isinstance(other, PackageTracker) and self._versions == other._versions and self._extras == other._extras

    def __repr__(self) -> str:
        return f"PackageTracker({self._versions!r}, extras={self._extras!r})"


def _format_spec(name: str, extras: Iterable[str], version: Version, marker: object = None) -> str:
    extras_str = f"[{','.join(sorted(extras))}]" if extras else ""  # ty: ignore[truthiness-test-of-iterable]
    marker_str = f"; {marker}" if marker else ""
    return f"{name}{extras_str}=={version}{marker_str}"


def _parse_pip_install(pip_output: str) -> PackageTracker:
    """Assumed input like: 'Using Python 3.11.8 environment at: <venv>\nResolved 1 package in 5ms\nUninstalled 1 package in 12ms\nInstalled 1 package in 18ms\n - numpy==2.4.2\n + numpy==2.4.1\n'
    Provided output: tracker with numpy 2.4.1."""
    rv = PackageTracker()
    for line in pip_output.splitlines():
        clean_line = line.strip()
        if not clean_line.startswith("+"):
            continue

        parts = clean_line.lstrip("+ ").split("==")
        if len(parts) != 2:
            logger.warning(f"Suspicious pip output: {clean_line} -- ignoring!")
            continue
        try:
            if " (from file" in parts[1]:
                version_raw = parts[1].split(" ", 1)[0]
            else:
                version_raw = parts[1]
            rv.add(parts[0], Version(version_raw))
        except Exception as e:
            logger.warning(f"failed to parse package {parts[0]} version {parts[1]} due to {repr(e)}-- ignoring!")
    return rv


def _maybe_imported_version(mod_name: str) -> Version | None:
    if mod_name in ("eccodes", "gribapi"):
        # the eccodes/gribapi __version__ is wrong, reporting that of eccodeslib
        # => we must go to the importlib. This *invalidates* the post install
        # check -- TODO after eccodes wheel fixed, remove this
        return None
    if mod_name in sys.modules:
        mod = sys.modules[mod_name]
        if hasattr(mod, "__version__"):
            try:
                return Version(mod.__version__)
            except Exception as e:
                logger.debug(f"failed to parse module {mod_name} version {mod.__version__} due to {repr(e)}-- ignoring!")
        else:
            logging.debug(f"Module '{mod_name}' is loaded, but has no __version__ attribute -- ignoring")
    return None


def _earthkit_install_spec() -> str:
    """Returns the install spec for earthkit-workflows suitable for uv pip install.

    For editable/source installs (dev mode) or local paths (.whl copied by
    the gateway), uses the local source path directly. Otherwise, pins to
    the currently installed version.
    """
    ek_version = importlib.metadata.version("earthkit-workflows")
    try:
        dist = importlib.metadata.distribution("earthkit-workflows")
        direct_url_text = dist.read_text("direct_url.json")
        if direct_url_text:
            info = orjson.loads(direct_url_text)
            url = info.get("url", "")
            if url.startswith("file://"):
                # NOTE this covers two+ scenarios:
                # and info.get("dir_info", {}).get("editable", False): # editable install
                # and 'archive_info' in info and url.endswith('whl'): # locally provided wheel
                path = url[len("file://") :]
                logger.debug(f"earthkit-workflows is file install at {path}")
                return path
    except Exception as e:
        logger.debug(f"could not read direct_url.json for earthkit-workflows: {repr(e)}")
    return f"earthkit-workflows=={ek_version}"


def _pip_index_flags(indices: Iterable[str]) -> list[str]:
    """Return uv pip install flags for the given custom package indices.

    Absolute filesystem paths are treated as local wheelhouse directories and
    mapped to ``--find-links``.  Everything else is assumed to be a remote
    package index URL and mapped to ``--extra-index-url`` (so the default PyPI
    index is still searched as a fallback).
    """
    flags: list[str] = []
    for idx in indices:
        if os.path.isabs(idx):
            flags += ["--find-links", idx]
        else:
            flags += ["--extra-index-url", idx]
    return flags


def _is_marker_inactive(req: Requirement) -> bool:
    """True if the requirement has an environment marker that evaluates to False here."""
    return req.marker is not None and not req.marker.evaluate()


def initial_venv_packages() -> list[str]:
    """Returns the list of packages to install into a fresh worker venv.

    Used by setup.py to create the initial venv, and by PackagesEnv to
    pre-populate its installed-packages state.
    """
    return [_earthkit_install_spec()]


def _parse_editable_paths_from_pip_output(pip_output: str) -> list[str]:
    """Extract local source paths for editable installs from pip/uv install output.

    We do this post-install rather than pre-install (e.g. scanning the -e specs) because
    uv may satisfy transitive dependencies via local file:// paths too -- for example when
    a workspace package declares another workspace package as a dependency, uv resolves it
    as an editable install without an explicit -e flag in our request.  Parsing the output
    captures all such recursive editable installs that we would otherwise miss.

    Matches lines like:
      + fiab-plugin-test==0.1.0 (from file:///home/.../fiab-plugin-test)
    """
    paths: list[str] = []
    for line in pip_output.splitlines():
        clean_line = line.strip()
        if not clean_line.startswith("+"):
            continue
        match = re.search(r"\(from file://([^)]+)\)", clean_line)
        if match:
            paths.append(match.group(1))
    return paths


def _extend_sys_path_for_editables(editable_paths: list[str]) -> None:
    """Extend sys.path with the src/ subdirectory of each editable install path.

    NOTE: This assumes the src-layout convention (PEP 517) where package code lives
    in <editable_path>/src/. The flat layout (code directly in <editable_path>/) is
    not handled. To support it, one could inspect the editable package's pyproject.toml
    for the [tool.setuptools.package-dir] / [tool.hatch.build.targets.wheel] source
    root setting, or fall back to <editable_path>/ itself when no src/ subdirectory
    is present.
    """
    for path in editable_paths:
        src_path = os.path.join(path, "src")
        if src_path not in sys.path:
            logger.debug(f"extending sys.path with editable install src path: {src_path}")
            sys.path.insert(0, src_path)
        else:
            logger.debug(f"editable install src path already in sys.path: {src_path}")


def _is_ignorable_module(top_level: str) -> bool:
    # stdlib modules and private/internal modules (eg __main__, _distutils_hack)
    return top_level in sys.stdlib_module_names or top_level.startswith("_")


def _is_ignorable_dist(dist_name: str, dist_version: Version) -> bool:
    # editable/local installs such as that of cascade itself should not be put to
    # the pip command as that wont be resolvable! We need to rely on caching here
    if dist_version.dev is not None or dist_version.local is not None:
        return True
    if dist_version == Version("0.0.0"):
        return True
    try:
        distribution = importlib.metadata.distribution(dist_name)
        if hasattr(distribution, "origin"):
            origin = distribution.origin
            if hasattr(origin, "url") and isinstance(origin.url, str) and origin.url.startswith("file://"):
                return True
    except Exception:
        pass
    return False


class PackagesEnv(AbstractContextManager):
    """Context manager responsible for runtime pip installs.

    Tracks installed packages and caches the module->dist_name mapping for imported
    modules. importlib.metadata.packages_distributions() is not cached by Python
    itself (it rescans all package metadata on every call), so we maintain our own
    permanent per-module cache to avoid repeated scans.

    We only protect already-imported modules from version changes: those are the
    only modules that cannot be safely re-loaded in a running process. Non-imported
    packages can be freely changed by pip.
    """

    def __init__(self, initial_installed: PackageTracker | None = None, pip_indices: Iterable[str] = ()) -> None:
        self.clean = True
        self._pip_index_flags: list[str] = _pip_index_flags(pip_indices)
        # dist_name -> version (and extras), tracks what has been installed into this venv.
        # Seeded from the pip output of create_venv() so that all transitive deps
        # are known upfront and _is_already_satisfied can be a pure dict lookup.
        self._installed: PackageTracker = initial_installed if initial_installed is not None else PackageTracker()
        # module_name -> dist_name (or None if no dist found).
        # Populated lazily via _populate_dist_cache(). None entries are kept permanently:
        # modules without a dist are typically oddities and gaining a dist post-install
        # is not a realistic scenario we need to handle.
        self._dist_name_cache: dict[str, str | None] = {}
        # Pre-populate cache for the initially installed packages so that packages_distributions()
        # is not needed for those modules when they are later imported.
        self._cache_dist_modules(self._installed)

    def _populate_dist_cache(self, mod_names: set[str]) -> None:
        """Batch-populate the dist_name cache for a set of module names.

        Falls back to packages_distributions() for modules not already cached by
        _cache_dist_modules(). packages_distributions() rescans all installed package
        metadata (~130ms on a typical venv) so we only call it when there are truly
        uncached modules that need lookup.
        """
        new_mods = {m for m in mod_names if m not in self._dist_name_cache and not _is_ignorable_module(m)}
        if not new_mods:
            return
        pkg_dist = importlib.metadata.packages_distributions()
        for mod in new_mods:
            maybe = pkg_dist.get(mod, [])
            self._dist_name_cache[mod] = maybe[0] if maybe else None

    def _cache_dist_modules(self, dist_names: Iterable[str]) -> None:
        """Pre-populate the dist_name cache from the dist->modules direction.

        Cheaper than packages_distributions() when only a few dists are known:
        each individual dist lookup takes ~0.5ms vs ~130ms for a full scan.
        Called after each install for the newly installed dists, and at __init__
        for the initially installed packages. This way, when those modules are later
        imported and _populate_dist_cache() is called, they are already cached and
        packages_distributions() is not invoked for them.
        """
        for dist_name in dist_names:
            try:
                handle = importlib.metadata.distribution(dist_name)
                top_level = handle.read_text("top_level.txt")
                if top_level:
                    modules = top_level.split()
                elif handle.files:
                    modules = list({path.parts[0] for path in handle.files if path.suffix == ".py"})
                else:
                    modules = []
                for mod in modules:
                    if not _is_ignorable_module(mod):
                        self._dist_name_cache[mod] = dist_name
            except Exception:
                pass

    def _import_pins(self) -> PackageTracker:
        """Return the dist_name -> version tracker for all currently imported top-level modules.

        Version is fetched from importlib.metadata rather than module.__version__,
        because importlib.metadata gives the pip-installable dist version:
        - for torch, __version__ adds a local +cu126 tag that is not in the wheel name
        - for ecmwf libs, __version__ omits the 4th build counter that IS in the wheel name
        Using importlib.metadata gives us the correct installable version in both cases.
        """
        imported = set(name.split(".")[0] for name in sys.modules)
        self._populate_dist_cache(imported)

        pins = PackageTracker()
        for name in imported:
            if _is_ignorable_module(name):
                continue
            dist_name = self._dist_name_cache.get(name)
            if dist_name is None:
                logger.debug(f"failed to provide install pin for imported: {name!r}")
                continue
            try:
                version = Version(importlib.metadata.version(dist_name))
            except importlib.metadata.PackageNotFoundError:
                continue
            if not _is_ignorable_dist(dist_name, version):
                pins.add(dist_name, version)
        return pins

    def _prefer_installed(self, packages: list[str]) -> list[str]:
        """Pin user-requested packages to their currently-imported version where
        compatible, and append pins for all other imported distributions.

        We only protect imported modules because those are the only ones that cannot
        be safely changed in a running process.
        """
        import_pins = self._import_pins()
        result: list[str] = []

        for package_spec in packages:
            try:
                # NOTE raises InvalidRequirement for things like `-e /path` or bare wheel paths,
                # which we then pass through as-is
                req = Requirement(package_spec)
                if req.url or _is_marker_inactive(req):
                    # direct url cannot be rewritten to name==ver, inactive marker does not apply
                    result.append(package_spec)
                    continue
                pin_version = import_pins.maybe_version(req.name)
                if pin_version is None:
                    result.append(package_spec)
                # NOTE prereleases=True because the pin is what is already imported
                elif req.specifier.contains(pin_version, prereleases=True):
                    # no constraint or compatible constraint -> pin to imported version,
                    # keeping the marker, and extras -- the union of the requested and all those
                    # installed so far, since the dist is imported and thus has all of them active
                    extras = {canonicalize_name(e) for e in req.extras} | self._installed.extras_of(req.name)
                    result.append(_format_spec(req.name, extras, pin_version, req.marker))
                else:
                    # constraint conflicts with imported version -> pass through and let
                    # _check_conflicts or post-install verify catch it
                    logger.warning(f"will upgrade a package {req.name} -- may cause issues in post-verify")
                    result.append(package_spec)
            except Exception:
                logger.warning(f"failed to discern preference for package {package_spec} -- continuing")
                result.append(package_spec)

        # Append pins for all imported distributions not already covered above.
        # This prevents pip from silently downgrading or upgrading loaded modules
        # when resolving transitive dependencies.
        for dist, version in import_pins.items():
            result.append(_format_spec(dist, self._installed.extras_of(dist), version))

        return result

    def _check_conflicts(self, packages: list[str]) -> list[ResolutionIssue]:
        """Pre-pip conflict detection.

        Groups package specs by canonicalized name (ignoring extras) and checks whether
        any exact == pin is incompatible with another spec for the same package. Emits
        at most one ResolutionIssue per conflicting package name. Specs that are not
        parseable, direct URLs, or with an inactive marker are skipped.
        """
        specs: dict[str, list[SpecifierSet]] = {}
        for pkg in packages:
            try:
                req = Requirement(pkg)
                if req.url or _is_marker_inactive(req):
                    continue
                specs.setdefault(canonicalize_name(req.name), []).append(req.specifier)
            except Exception:
                continue

        issues: list[ResolutionIssue] = []
        for name, specsets in specs.items():
            if len(specsets) <= 1:
                continue
            conflict: str | None = None
            for i, si in enumerate(specsets):
                for spec_item in si:
                    if spec_item.operator == "==":
                        try:
                            pin_ver = Version(spec_item.version)
                            for j, sj in enumerate(specsets):
                                if j != i and str(sj) and pin_ver not in sj:
                                    conflict = f"{name} pinned to {pin_ver} but {sj} also required"
                                    break
                        except Exception:
                            pass
                    if conflict:
                        break
                if conflict:
                    break
            if conflict:
                issues.append(ResolutionIssue(conflict))

        return issues

    def _postinstall_verify(self, pip_output: str) -> list[PostverifyIssue]:
        """Check that no already-imported module has a version mismatch with what pip just installed.

        Uses the dist_name cache to map module names to distributions, iterating
        in the import->dist direction (rather than dist->modules) for efficiency.

        We compare base_version (stripping local/build parts like +cu126) because pip
        reports the base wheel version while __version__ may include build discriminators.
        """
        installed_packages = _parse_pip_install(pip_output)
        if not installed_packages:
            return []

        imported = set(name.split(".")[0] for name in sys.modules)
        self._populate_dist_cache(imported)

        dist_to_issues: dict[str, list[tuple[str, Version]]] = {}
        for mod_name in imported:
            if _is_ignorable_module(mod_name):
                continue
            dist_name = self._dist_name_cache.get(mod_name)
            if dist_name is None:
                continue
            desired_version = installed_packages.maybe_version(dist_name)
            if desired_version is None:
                continue
            mod_ver = _maybe_imported_version(mod_name)
            if mod_ver is None:
                continue
            if mod_ver.base_version != desired_version.base_version:
                dist_to_issues.setdefault(dist_name, []).append((mod_name, mod_ver))

        return [
            PostverifyIssue(
                dist_name=dist_name, desired_version=cast(Version, installed_packages.maybe_version(dist_name)), mod_issues=mod_issues
            )
            for dist_name, mod_issues in dist_to_issues.items()
        ]

    def _is_already_satisfied(self, packages: list[str]) -> bool:
        """Return True if every specifier in packages is satisfied by an already-installed package.

        Performs a pure in-memory lookup against self._installed.  Returns False
        conservatively for any specifier that cannot be verified, so that pip is still invoked.

        self._installed is pre-populated from the venv creation pip output (covering all
        transitive deps) and updated after every extend() call.  Packages outside that set
        (e.g. installed by uv venv itself rather than pip) will cause a single no-op pip
        invocation, after which extend() back-fills their entry so subsequent calls are free.

        Specs with extras or a direct URL always return False, as _installed tracks neither
        the activated extras nor the origin of a package, so pip must run. Specs whose marker
        is inactive in this environment do not apply and are treated as satisfied.
        """
        for pkg_spec in packages:
            try:
                if pkg_spec.startswith("-e"):
                    pkg_spec = pkg_spec[len("-e") :].strip()
                if os.path.isdir(pkg_spec):
                    name = os.path.split(pkg_spec)[1]
                    req = Requirement(name)
                else:
                    req = Requirement(pkg_spec)
                    name = req.name

                if _is_marker_inactive(req):
                    logger.debug(f"marker of {pkg_spec!r} is not active, skipping")
                    continue
                if req.extras or req.url:
                    logger.debug(f"{pkg_spec!r} has extras or direct url, will run pip")
                    return False

                installed_version = self._installed.maybe_version(name)
                if installed_version is None:
                    logger.debug(f"package {name!r} not in installed cache, will run pip")
                    return False

                if installed_version not in req.specifier:
                    logger.debug(f"installed {name}=={installed_version} does not satisfy {req.specifier!r}, will run pip")
                    return False
            except Exception as e:
                logger.debug(f"could not verify satisfaction for {pkg_spec!r} because of {repr(e)}, will run pip")
                return False
        return True

    def extend(self, packages: list[str]) -> None:
        if not packages:
            return

        if self._is_already_satisfied(packages):
            logger.debug(f"all {len(packages)} requested packages already satisfied, skipping pip")
            return

        # Save the user-requested packages before _prefer_installed expands them, so we can
        # back-fill _installed for any packages pip treated as no-ops (already installed but
        # not yet tracked — e.g. packages installed by uv venv rather than by pip).
        user_packages = packages

        packages = list(self._prefer_installed(packages))

        conflicts = self._check_conflicts(packages)
        if conflicts:
            raise PkgInstallException(cast(list[PostverifyIssue | ResolutionIssue], conflicts), self.clean)

        logger.debug(f"installing {len(packages)} packages")
        logger.debug(f"installing packages: {','.join(packages)}")
        install_command = list(Commands.install_command)
        install_command += self._pip_index_flags
        install_command.extend(set(packages))
        logger.debug(f"running install command: {' '.join(install_command)}")
        install_output = run_command(install_command, lambda r: check_install_result(r, self.clean)).stderr
        logger.debug(f"install result: {install_output}")

        newly_installed = _parse_pip_install(install_output)
        self._installed.update(newly_installed)
        self._cache_dist_modules(newly_installed)

        # Back-fill _installed for packages that pip reported as already satisfied (no + line).
        # Without this, packages that exist in the venv but were never seen by _parse_pip_install
        # would cause a no-op pip invocation on every subsequent extend() call for the same spec.
        for pkg_spec in user_packages:
            try:
                req = Requirement(pkg_spec)
                if req.url or _is_marker_inactive(req):
                    continue
                if req.name not in self._installed:
                    self._installed.add(req.name, Version(importlib.metadata.version(req.name)))
                self._installed.add_extras(req.name, req.extras)

            except Exception:
                pass

        install_issues = self._postinstall_verify(install_output)
        if install_issues:
            raise PkgInstallException(cast(list[PostverifyIssue | ResolutionIssue], install_issues), self.clean)

        # NOTE do *not* invalidate caches before postinstall verify, that could
        # hide some issues. But afterwards this is important to actually allow
        # importing the modules
        importlib.invalidate_caches()
        editable_paths = _parse_editable_paths_from_pip_output(install_output)
        if editable_paths:
            _extend_sys_path_for_editables(editable_paths)
        self.clean = False

    def __exit__(self, exc_type, exc_val, exc_tb) -> Literal[False]:
        return False
