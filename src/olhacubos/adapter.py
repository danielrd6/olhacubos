"""Adapter between IFSCube line-fit output files and the viewer.

This is the *only* module that knows the FITS layout. The GUI works with the
`FitResult` object below and never touches FITS directly. If the output format
changes, only this file needs updating.

Layout assumed (numpy axis order, as returned by astropy):
    RESTWAVE            (nwave,)
    FITSPEC, VAR, FITCONT, STELLAR, MODEL   (nwave, ny, nx)
    SOLUTION            (npar, ny, nx)          parameters, ordered as PARNAMES
    FLUX_M/D, EQW_M/D   (nfeat, ny, nx)         ordered as FEATWL
    RED_CHI, STATUS, MASK2D                     (ny, nx)
    PARNAMES            table: component, parameter
    FEATWL              table: feature, rest_wavelength
    FITCONFIG           table: parameters, values   (flattened "section.key")

Line profile convention (verified against MODEL on the NGC 3081 example):
    mu       = rest * (1 + v / c)
    sigma_wl = mu * sigma / c
    line     = A * exp(-0.5 * ((wave - mu) / sigma_wl) ** 2)
    MODEL    = FITCONT + sum(lines)           (inside the fitting window)

STELLAR, when present, is the stellar population spectrum and is drawn as is.
Components are drawn on the model baseline, MODEL - sum(lines), rather than on
FITCONT, so they always meet the total model even if MODEL contains more than
FITCONT + lines (see FitResult.baseline).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from astropy.io import fits

C_KMS = 299792.458
REQUIRED = ("RESTWAVE", "FITSPEC", "MODEL", "FITCONT", "SOLUTION",
            "PARNAMES", "FEATWL")


class UnsupportedFileError(Exception):
    """Raised when a file does not look like an IFSCube line-fit output."""


@dataclass
class MapSpec:
    key: str
    label: str
    unit: str
    data: np.ndarray  # (ny, nx), masked spaxels are NaN


@dataclass
class FitResult:
    path: Path
    object_name: str
    bunit: str
    wave: np.ndarray
    flux: np.ndarray
    var: np.ndarray | None
    cont: np.ndarray
    model: np.ndarray
    solution: np.ndarray
    par_names: list[tuple[str, str]]
    features: dict[str, float]          # feature name -> rest wavelength
    function: str
    config: dict[str, str]
    maps: list[MapSpec]
    invalid: np.ndarray                 # (ny, nx) bool: masked / not fitted
    warnings: list[str] = field(default_factory=list)
    headers: list[tuple[str, str]] = field(default_factory=list)  # (label, text) per HDU
    stellar: np.ndarray | None = None   # (nwave, ny, nx) stellar population spectrum

    # ------------------------------------------------------------------
    @property
    def shape(self) -> tuple[int, int]:
        return self.invalid.shape

    def is_valid(self, row: int, col: int) -> bool:
        ny, nx = self.shape
        return 0 <= row < ny and 0 <= col < nx and not self.invalid[row, col]

    def spectrum(self, row: int, col: int) -> dict[str, np.ndarray]:
        out = {
            "data": self.flux[:, row, col],
            "model": self.model[:, row, col],
            "continuum": self.cont[:, row, col],
            "residual": self.flux[:, row, col] - self.model[:, row, col],
        }
        if self.stellar is not None:
            out["stellar"] = self.stellar[:, row, col]
        return out

    def fit_window(self, row: int, col: int) -> tuple[float, float] | None:
        """Wavelength range where the model is defined (finite)."""
        ok = np.isfinite(self.model[:, row, col])
        if not ok.any():
            return None
        w = self.wave[ok]
        return float(w[0]), float(w[-1])

    def lines(self, row: int, col: int) -> dict[str, np.ndarray]:
        """Each line profile alone (no continuum), from the fitted parameters.

        Only the Gaussian profile is implemented. Other functions return {}.
        """
        if self.function != "gaussian":
            return {}
        out: dict[str, np.ndarray] = {}
        sol = self.solution[:, row, col]
        by_comp: dict[str, dict[str, float]] = {}
        for value, (comp, par) in zip(sol, self.par_names):
            by_comp.setdefault(comp, {})[par] = float(value)
        for comp, p in by_comp.items():
            rest = self.features.get(comp)
            if rest is None or not {"amplitude", "velocity", "sigma"} <= p.keys():
                continue
            mu = rest * (1.0 + p["velocity"] / C_KMS)
            sg = mu * p["sigma"] / C_KMS
            if not np.isfinite(sg) or sg <= 0:
                continue
            out[comp] = p["amplitude"] * np.exp(-0.5 * ((self.wave - mu) / sg) ** 2)
        return out

    def baseline(self, row: int, col: int) -> np.ndarray:
        """What the lines sit on in the model: MODEL - sum(lines).

        Equals FITCONT when MODEL = FITCONT + lines, but stays correct if the
        model also contains something else (e.g. a stellar component). Falls
        back to FITCONT where no line is reconstructed or MODEL is undefined.
        """
        lines = self.lines(row, col)
        cont = self.cont[:, row, col]
        if not lines:
            return cont
        base = self.model[:, row, col] - np.sum(list(lines.values()), axis=0)
        return np.where(np.isfinite(base), base, cont)

    def components(self, row: int, col: int) -> dict[str, np.ndarray]:
        """Each line drawn on top of the model baseline, so that the components
        visually meet the total model (see `baseline`)."""
        base = self.baseline(row, col)
        return {k: base + v for k, v in self.lines(row, col).items()}

    def baseline_kind(self, row: int, col: int, rtol=1e-3) -> str:
        """What the model baseline is made of: 'FITCONT', 'FITCONT + STELLAR',
        or 'other' (neither), so the GUI can say so."""
        ok = np.isfinite(self.model[:, row, col])
        if not ok.any() or not self.lines(row, col):
            return "FITCONT"
        b = self.baseline(row, col)[ok]
        c = self.cont[:, row, col][ok]
        tol = rtol * (np.nanmax(np.abs(self.model[:, row, col][ok])) or 1.0)
        if np.nanmax(np.abs(b - c)) <= tol:
            return "FITCONT"
        if self.stellar is not None and \
                np.nanmax(np.abs(b - c - self.stellar[:, row, col][ok])) <= tol:
            return "FITCONT + STELLAR"
        return "other"

    def continuum_windows(self) -> list[tuple[float, float]]:
        """Continuum sideband pairs from the config (first feature that has them)."""
        for feat in self.features:
            raw = self.config.get(f"{feat}.continuum_windows")
            if not raw:
                continue
            try:
                v = [float(x) for x in raw.replace(",", " ").split()]
            except ValueError:
                continue
            if len(v) >= 4:
                return [(v[0], v[1]), (v[2], v[3])]
        return []


    def fit_info(self, row: int, col: int) -> dict:
        """Everything known about the fit of one spaxel, ready for display.

        Returns a dict with: title, summary [(label, value)],
        parameters [(component, parameter, value, unit)],
        lines [(feature, rest, flux_m, flux_d, eqw_m, eqw_d)],
        config [(key, value)].
        """
        valid = self.is_valid(row, col)
        mv = {m.key: m.data[row, col] for m in self.maps}
        unit = {m.key: m.unit for m in self.maps}
        info: dict = {
            "title": f"spaxel (x={col}, y={row})",
            "summary": [("File", self.path.name), ("Object", self.object_name),
                        ("Spaxel (x, y)", f"{col}, {row}"),
                        ("Line profile", self.function or "unknown")],
            "parameters": [], "lines": [],
            "config": list(self.config.items()),
        }
        if not valid:
            info["summary"].append(("State", "masked / not fitted"))
            return info
        win = self.fit_window(row, col)
        npts = int(np.isfinite(self.model[:, row, col]).sum())
        info["summary"] += [
            ("Reduced χ²", mv.get("RED_CHI", float("nan"))),
            ("Optimizer status", mv.get("STATUS", float("nan"))),
            ("Fit window (Å)", f"{win[0]:.2f} – {win[1]:.2f}" if win else "—"),
            ("Points in fit window", npts),
            ("Continuum windows (Å)",
             ";  ".join(f"{a:g} – {b:g}" for a, b in self.continuum_windows()) or "—"),
        ]
        for i, (comp, par) in enumerate(self.par_names):
            info["parameters"].append(
                (comp, par, float(self.solution[i, row, col]),
                 unit.get(f"SOL:{comp}.{par}", "")))
        nan = float("nan")
        for feat, rest in self.features.items():
            info["lines"].append((feat, rest, mv.get(f"FLUX_M:{feat}", nan),
                                  mv.get(f"FLUX_D:{feat}", nan),
                                  mv.get(f"EQW_M:{feat}", nan),
                                  mv.get(f"EQW_D:{feat}", nan)))
        return info


# ----------------------------------------------------------------------
def _hdu_label(i: int, hdu) -> str:
    """e.g. '3  SOLUTION  (image 6×8×9)' or '5  PARNAMES  (table, 9 rows)'."""
    name = hdu.name or ("PRIMARY" if i == 0 else "")
    if isinstance(hdu, (fits.BinTableHDU, fits.TableHDU)):
        kind = f"table, {hdu.header.get('NAXIS2', 0)} rows"
    else:
        n = hdu.header.get("NAXIS", 0)
        dims = [hdu.header.get(f"NAXIS{k}", 0) for k in range(1, n + 1)]
        kind = "image " + "×".join(map(str, dims)) if n else "no data"
    return f"{i}  {name}  ({kind})"


def _header_text(header) -> str:
    return "\n".join(str(card).rstrip() for card in header.cards)


def _table_rows(hdu) -> list[tuple]:
    return [tuple(str(x).strip() if not isinstance(x, (int, float, np.number))
                  else x for x in row) for row in hdu.data]


def load(path: str | Path) -> FitResult:
    path = Path(path)
    with fits.open(path) as hdul:
        names = {h.name for h in hdul}
        missing = [n for n in REQUIRED if n not in names]
        if missing:
            raise UnsupportedFileError(
                f"{path.name}: not a recognised IFSCube line-fit file "
                f"(missing extensions: {', '.join(missing)})")

        def arr(name, dtype=float):
            return np.asarray(hdul[name].data, dtype=dtype) if name in names else None

        wave = arr("RESTWAVE")
        flux, cont, model = arr("FITSPEC"), arr("FITCONT"), arr("MODEL")
        var, sol = arr("VAR"), arr("SOLUTION")
        stellar = arr("STELLAR")
        if stellar is not None and stellar.shape != flux.shape:
            stellar = None
        par_names = [(r[0], r[1]) for r in _table_rows(hdul["PARNAMES"])]
        features = {r[0]: float(r[1]) for r in _table_rows(hdul["FEATWL"])}
        config = {r[0]: r[1] for r in _table_rows(hdul["FITCONFIG"])} \
            if "FITCONFIG" in names else {}
        function = str(hdul["SOLUTION"].header.get("FUNCTION", "")).lower()
        object_name = str(hdul[0].header.get("OBJECT", path.stem))
        bunit = str(hdul[0].header.get("BUNIT", "")).strip()

        headers = [(_hdu_label(i, h), _header_text(h.header))
                   for i, h in enumerate(hdul)]

        ny, nx = flux.shape[1:]
        invalid = np.isnan(model).all(axis=0)
        if "MASK2D" in names:
            invalid |= arr("MASK2D", int).astype(bool)

        warnings: list[str] = []
        if function != "gaussian":
            warnings.append(f"Line profile '{function}' is not implemented; "
                            "individual components will not be drawn.")
        if sol.shape[0] != len(par_names):
            raise UnsupportedFileError("SOLUTION and PARNAMES disagree in size.")

        flux_unit = f"{bunit}·Å" if bunit else "Å × flux density"
        maps: list[MapSpec] = []

        def add(key, label, unit, data):
            d = np.array(data, dtype=float)
            d[invalid] = np.nan
            maps.append(MapSpec(key, label, unit, d))

        for i, feat in enumerate(features):
            for ext, label, unit in (("FLUX_M", "flux (model)", flux_unit),
                                     ("FLUX_D", "flux (direct)", flux_unit),
                                     ("EQW_M", "EW (model)", "Å"),
                                     ("EQW_D", "EW (direct)", "Å")):
                if ext in names and hdul[ext].data.shape[0] > i:
                    add(f"{ext}:{feat}", f"{feat} · {label}", unit, hdul[ext].data[i])
        units = {"amplitude": bunit, "velocity": "km/s", "sigma": "km/s"}
        for i, (comp, par) in enumerate(par_names):
            add(f"SOL:{comp}.{par}", f"{comp} · {par}", units.get(par, ""), sol[i])
        if "RED_CHI" in names:
            add("RED_CHI", "reduced χ²", "", hdul["RED_CHI"].data)
        if "STATUS" in names:
            add("STATUS", "optimizer status", "", hdul["STATUS"].data)

    return FitResult(path, object_name, bunit, wave, flux, var, cont, model, sol,
                     par_names, features, function, config, maps, invalid, warnings,
                     headers, stellar)
