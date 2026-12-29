import xradar as xd 
import numpy as np
import xarray as xr
import netCDF4
import pandas as pd

# code copied from ZVAD_test_notebook.ipynb github.com/zwlwx01/Z-VAD-

# define the variable name for the velocity field you want to extract
def retrieve_datatree_from_file(filename, velocity_var):

    # open the netCDF file as a DataTree object 
    dt = xd.open_datatree(filename, engine="cfradial1")

    print("Retrieved ...\n", dt)
    
    # list the sweep names in the DataTree object
  # sweep_names = [n for n in dt.children if n.startswith("sweep_")]
  # print(sweep_names)  # ['sweep_0', 'sweep_1', ..., 'sweep_15']
  # 
  # # define the variable name for the velocity field you want to extract
  # # velocity_var = "Edc_VEL"  # or "c_VEL" / "Edc_VEL" if you want the corrected field
  # # extract the velocity data for the selected sweeps into a dictionary
  # selected_sweeps = sweep_names  #  ["sweep_0", "sweep_1", "sweep_2"]
  # velocities = {s: dt[s][velocity_var] for s in selected_sweeps}
  # 
  # # check for fill values / NaNs from the mask
  # # print(velocities["sweep_0"].isnull().sum().item(), "masked gates out of", velocities["sweep_0"].size)
  # 
  # # check the actual elevation angle for each of these sweeps
  # for s in selected_sweeps:                       # ["sweep_0", "sweep_1", "sweep_2"]:
  #     print(s, dt[s]["sweep_fixed_angle"].values)

    return dt

# --------



def list_sweep_elevations(dt):
    """Table of every sweep's fixed angle and mode metadata, for inspection
    before choosing selected_sweeps."""
    rows = []
    sweep_names = sorted(
        (n for n in dt.children if n.startswith("sweep_")),
        key=lambda s: int(s.split("_")[1]),
    )
    for s in sweep_names:
        ds = dt[s].ds
        rows.append({
            "sweep": s,
            "fixed_angle_deg": float(ds["sweep_fixed_angle"].values),
            "sweep_mode": str(ds["sweep_mode"].values) if "sweep_mode" in ds else None,
            "prt_mode": str(ds["prt_mode"].values) if "prt_mode" in ds else None,
        })
    return pd.DataFrame(rows)

def select_sweeps_by_elevation(dt, target_elevations_deg, tolerance_deg=0.2):
    """Resolve a list of desired elevation angles to the nearest matching
    sweep name(s) -- pick sweeps by angle instead of needing to already know
    xradar's internal sweep_N names. Raises if nothing is within
    tolerance_deg of a requested angle; warns (and picks the closest) if
    more than one sweep matches -- e.g. a SAILS/split-cut duplicate.
    """
    table = list_sweep_elevations(dt)
    resolved = []
    for target in target_elevations_deg:
        diffs = (table["fixed_angle_deg"] - target).abs()
        within = table[diffs <= tolerance_deg]
        if within.empty:
            closest = table.loc[diffs.idxmin(), "fixed_angle_deg"]
            raise ValueError(
                f"no sweep found within {tolerance_deg} deg of {target} deg "
                f"(closest available: {closest:.3f} deg)"
            )
        if len(within) > 1:
            print(f"warning: {len(within)} sweeps within {tolerance_deg} deg of "
                  f"{target} deg ({', '.join(within['sweep'])}) -- using the closest match")
        best = within.loc[diffs[within.index].idxmin(), "sweep"]
        resolved.append(best)
    return resolved
def select_unique_elevation_sweeps(dt, tolerance_deg=0.2, prefer=None):
    """Group sweeps whose fixed angle differs by less than tolerance_deg and
    keep one representative per group -- guards NEXRAD VCPs with
    SAILS/MESO-SAILS repeat low-level sweeps or split-cut surveillance/
    Doppler pairs from biasing the EVAD layer regression's n_k weighting.

    prefer: optional callable(sweep_name, dt) -> sortable key; the sweep
    with the SMALLEST key value in a duplicate-angle group is kept. If not
    given, the lowest-index sweep in each group is kept.
    """
    table = list_sweep_elevations(dt).sort_values("fixed_angle_deg").reset_index(drop=True)

    groups = []
    current = []
    for _, row in table.iterrows():
        if current and (row["fixed_angle_deg"] - current[-1]["fixed_angle_deg"]) > tolerance_deg:
            groups.append(current)
            current = []
        current.append(row)
    if current:
        groups.append(current)

    selected, dropped = [], []
    for group in groups:
        if len(group) == 1:
            selected.append(group[0]["sweep"])
            continue
        key = prefer if prefer is not None else (lambda s, _dt: int(s.split("_")[1]))
        ranked = sorted(group, key=lambda r: key(r["sweep"], dt))
        selected.append(ranked[0]["sweep"])
        dropped.extend(r["sweep"] for r in ranked[1:])

    if dropped:
        dropped_sorted = sorted(dropped, key=lambda s: int(s.split("_")[1]))
        print(f"dropped {len(dropped)} duplicate-elevation sweep(s): {', '.join(dropped_sorted)}")

    return sorted(selected, key=lambda s: int(s.split("_")[1]))

# --------

def compute_fourier_coefficients(azimuth, radial_velocity, n_harmonics,
                                 min_valid_rays, vr_std=None):
    """
    Compute the Fourier coefficients for a single VAD ring.

    Parameters
    ----------
    azimuth : ndarray (nrays,)
        Azimuth angles (degrees).

    radial_velocity : ndarray (nrays,)
        Radial velocity values for a single ring.

    n_harmonics : int
        Maximum harmonic order.

        2 = VAD Browning & Wexler (1968)
        3 = EVAD Matejka & Srivastava (1991)

    min_valid_rays : int
        Minimum number of valid rays required.

    vr_std : float or ndarray (nrays,), optional
        Per-ray radial velocity standard deviation (same shape/ray-ordering
        as ``radial_velocity``, before NaN-masking), used to weight the fit
        as ``1/vr_std**2`` (weighted least squares). A scalar applies the
        same weight to every ray. Default None: every ray is weighted
        equally (equivalent to ``vr_std=1.0`` everywhere), using the same
        unweighted (ordinary least squares) code path as before this
        parameter existed.
    Returns
    -------
    result : dict
        Always a dict (never None). ``result["valid"]`` is False when the ring
        is rejected, in which case ``result["reason"]`` explains why, and
        fit-only fields (``coefficients``, ``rmse``, ``r2``, ``vr_fit``,
        ``a0``, ``var_a0``, ``a1``/``b1``/...) are absent. ``n_valid``,
        ``az_coverage``, ``max_gap``, ``gap_start_deg``, ``gap_end_deg``, and
        ``max_wavenumber`` (the highest harmonic order the gap allows) are
        populated whenever there's at least one valid ray, regardless of
        ``valid``. ``n_harmonics_fit`` (``min(n_harmonics, max_wavenumber)``,
        the harmonic order actually fit) is populated only when
        ``max_wavenumber`` is not None -- a gap over 180 deg leaves even the
        mean unresolvable, and the ring is rejected outright. Harmonics above
        ``n_harmonics_fit`` are simply absent from the dict rather than set
        to NaN.
    """

    # ensure the azimuth and radial velocity arrays are numpy arrays
    azimuth_deg = np.asarray(azimuth)
    radial_velocity = np.asarray(radial_velocity)

    # remove any invalid data points (e.g., NaNs)
    valid = np.isfinite(azimuth_deg) & np.isfinite(radial_velocity)

    az_deg = azimuth_deg[valid]
    vr = radial_velocity[valid]

    # check the number of valid points
    n_valid = len(vr)
    result = {
        "valid": False,
        "reason": None,
        "n_valid": n_valid,
        "az_coverage": np.nan,
        "max_gap": np.nan,
        "gap_start_deg": np.nan,
        "gap_end_deg": np.nan,
        "max_wavenumber": np.nan,
        "n_harmonics_fit": np.nan,
        "n_harmonics": n_harmonics,
    }

    if n_valid < min_valid_rays:
        result["reason"] = "insufficient_valid_rays"
        return result

    # locate the azimuth gap: the largest angular gap between consecutive
    # valid rays (with wraparound at 360deg), and its start/end azimuth
    # -------------------------------------------
    az_sorted = np.sort(az_deg % 360)
    az_wrapped = np.concatenate([az_sorted, [az_sorted[0] + 360]])
    gaps = np.diff(az_wrapped)

    gap_idx = np.argmax(gaps)
    max_gap = gaps[gap_idx]
    gap_start = az_sorted[gap_idx]              # last valid azimuth before the gap
    gap_end = az_wrapped[gap_idx + 1] % 360      # next valid azimuth after the gap

    az_coverage = 360 - max_gap
    result.update({
        "az_coverage": az_coverage,
        "max_gap": max_gap,
        "gap_start_deg": gap_start,
        "gap_end_deg": gap_end,
    })

    # cap the harmonic order by the largest azimuth gap -- this is the only
    # azimuth-based QC gate (a gap concentrated in one spot is worse for the
    # higher harmonics than the same total coverage loss scattered around the
    # ring, so this is sharper than a flat coverage-percent threshold).
    # Thresholds match Table 2 of Cha & Bell (2021), built from the Monte
    # Carlo gap-size experiments of Lorsolo & Aksoy (2012): wavenumber 2
    # needs gap <= 60 deg, wavenumber 1 needs gap <= 90 deg, wavenumber 0
    # (the mean) needs gap <= 180 deg; beyond that, not even the mean is
    # resolvable.
    if max_gap <= 60.0:
        max_wavenumber = 2
    elif max_gap <= 90.0:
        max_wavenumber = 1
    elif max_gap <= 180.0:
        max_wavenumber = 0
    else:
        max_wavenumber = None

    result["max_wavenumber"] = max_wavenumber

    if max_wavenumber is None:
        result["reason"] = "azimuth_gap_exceeds_180deg"
        return result

    n_harmonics_fit = min(n_harmonics, max_wavenumber)
    result["n_harmonics_fit"] = n_harmonics_fit
    # build the Fourier design matrix
    # -------------------------------------------
    # convert the azimuth angles from degrees to radians
    phi = np.deg2rad(az_deg)

    # initialize the design matrix for the Fourier series
    columns = [np.ones_like(phi)]  # constant term

    for n in range(1, n_harmonics_fit + 1):
        columns.append(np.cos(n * phi))  # cosine term
        columns.append(np.sin(n * phi))  # sine term

    # stack the columns to create the design matrix
    A = np.column_stack(columns)

    if vr_std is None:
        # solve via the normal equations (matches Matejka & Srivastava 1991
        # eq. 3-6 and RadxEvad.cc's _AA/_bb formulation exactly) rather than
        # a generic lstsq, since we also need (A^T A)^-1 to get var(a0) for
        # the EVAD layer weighting (eq. 17 / RadxEvad.cc's weight formula).
        AtA = A.T @ A
        Atb = A.T @ vr
    else:
        # weighted least squares: each ray is weighted by 1/vr_std**2. A
        # scalar vr_std broadcasts to every ray; an array is masked the same
        # way as az_deg/vr. Generalizes the normal-equations solve above to
        # per-ray uncertainty rather than assuming every ray is equally
        # trustworthy.
        vr_std_arr = np.asarray(vr_std, dtype=float)
        sigma = vr_std_arr[valid] if vr_std_arr.ndim > 0 else vr_std_arr
        weights = 1.0 / np.broadcast_to(sigma, (n_valid,)) ** 2
        AtA = A.T @ (A * weights[:, None])
        Atb = A.T @ (weights * vr)
    AtA_inv = np.linalg.inv(AtA)
    coeffs = AtA_inv @ Atb

    # reconstruct the fitted radial velocity from the Fourier coefficients
    vr_fit = A @ coeffs

    # QC diagnostics
    # -------------------------------------------
    # calculate the RMSE of the fit
    rmse = np.sqrt(np.mean((vr - vr_fit) ** 2))

    # calculate the coefficient of determination (R2)
    ss_res = np.sum((vr - vr_fit) ** 2)

    ss_tot = np.sum(
        (vr - np.mean(vr)) ** 2
    )

    r2 = np.nan

    if ss_tot > 0:
        r2 = 1.0 - ss_res / ss_tot

    # estimated variance about the regression (eq. 6), and the variance of
    # each coefficient (eq. 5): var(a_i) = (A^T A)^-1_{i,i} * s^2
    dof = n_valid - A.shape[1]
    if vr_std is None:
        s2 = ss_res / dof if dof > 0 else np.nan
    else:
        # same eq. 6 formula, generalized to the weighted residual sum of
        # squares so var(a_i) reflects the per-ray weights used in the solve
        weighted_ss_res = np.sum(weights * (vr - vr_fit) ** 2)
        s2 = weighted_ss_res / dof if dof > 0 else np.nan
    var_coeffs = s2 * np.diag(AtA_inv)
    # record the fit results and diagnostics
    result.update({
        "valid": True,
        "coefficients": coeffs,
        "rmse": rmse,
        "r2": r2,
        "vr_fit": vr_fit,
        "a0": coeffs[0],  # constant (mean radial velocity) term
        "var_a0": var_coeffs[0],
    })

    # extract the individual Fourier coefficients into the result dictionary.
    # a_n is defined as the sin(n*phi) coefficient and b_n as the cos(n*phi)
    # coefficient (not the reverse), so that a1/b1 map directly onto Browning &
    # Wexler (1968)'s convention: a1 -> u, b1 -> v (see wind_from_a1_b1 below).
    # Only n_harmonics_fit of them exist here -- harmonics above that were
    # capped by the azimuth-gap check above and are simply absent.
    idx = 1

    for n in range(1, n_harmonics_fit + 1):

        result[f"a{n}"] = coeffs[idx + 1]
        result[f"b{n}"] = coeffs[idx]

        idx += 2

    # return the result dictionary
    return result

# -----------

# xradar's radar_crs()/get_x_y_z() need scalar site longitude/latitude/altitude,
# but this file stores them per-ray. They're constant here (one stationary radar),
# so reducing to scalars is safe -- the assertions below catch a genuinely mobile
# platform instead of silently mis-georeferencing it.
#
# longitude/latitude/altitude live on the parent node, not the sweep node itself --
# to_dataset(inherit="all_coords") pulls them in, matching xradar's own get_x_y_z_tree.
#
# xradar bakes the real site altitude into z (making it height above sea level,
# not above the antenna). We feed altitude=0.0 here instead, so z comes out as
# pure beam-height-above-the-instrument; the real altitude is kept separately
# below for reference/logging.
#
# This cell mutates dt in place, so re-running it would read back its own
# already-zeroed altitude. _site_altitude_captured guards against that --
# restart the kernel (or `del _site_altitude_captured`) if you load a
# different file and need to recapture the real altitude.

def georef_gate_height_per_sweep(dt, _site_altitude_captured = None):

    # if "_site_altitude_captured" not in globals():
    #    _site_altitude_captured = None
    
    for s in dt.children:
        if s.startswith("sweep_"):
            ds = dt[s].to_dataset(inherit="all_coords")
            lon_vals = np.unique(ds["longitude"].values)
            lat_vals = np.unique(ds["latitude"].values)
            alt_vals = np.unique(ds["altitude"].values)
            assert len(lon_vals) == 1 and len(lat_vals) == 1 and len(alt_vals) == 1, (
                f"{s}: site longitude/latitude/altitude are not constant -- this radar "
                "may be mobile, and reducing to a single scalar would silently corrupt "
                "georeferencing."
            )
            if _site_altitude_captured is None:
                _site_altitude_captured = float(alt_vals[0])
            dt[s].ds = ds.assign_coords(
                longitude=float(lon_vals[0]),
                latitude=float(lat_vals[0]),
                altitude=0.0,  # intentionally not alt_vals[0] -- see note above
            )
    return _site_altitude_captured, dt 
# ------------

def unfold_ring_by_continuity(az_deg, vr_raw, nyquist_velocity):
    """Dealias a ring using only its own data and nyquist_velocity: walk
    rays in azimuth order and correct any jump larger than nyquist_velocity
    by the nearest multiple of 2*nyquist_velocity.

    Cannot detect a uniform whole-ring fold offset (every ray shifted by
    the same amount) -- nothing about ray-to-ray continuity reveals that.

    Returns (vr_unfolded, n_folded_rays).
    """
    az_deg = np.asarray(az_deg)
    vr_raw = np.asarray(vr_raw)

    order = np.argsort(az_deg % 360)
    valid_sorted = np.isfinite(vr_raw[order])
    orig_indices = order[valid_sorted]   # original ray index, azimuth-sorted, valid only
    vr_valid = vr_raw[orig_indices].copy()

    n_folded = 0
    for i in range(1, len(vr_valid)):
        n_folds = round((vr_valid[i] - vr_valid[i - 1]) / (2.0 * nyquist_velocity))
        if n_folds != 0:
            vr_valid[i] -= n_folds * 2.0 * nyquist_velocity
            n_folded += 1


    result = vr_raw.copy()
    result[orig_indices] = vr_valid
    return result, n_folded

def unfold_ring_by_gradient(az_deg, vr_raw, outlier_factor=5.0):
    """Dealias a ring using the gradient-based approach of Gao et al. (2004,
    the GVAD method): compute the azimuthal gradient of Vr between adjacent
    rays, flag gradients that are statistical outliers (a fold shows up as a
    gradient many times larger than its neighbors) and replace them with the
    local median gradient, then reconstruct the ring by integrating the
    cleaned gradient field back into a velocity curve.

    Unlike unfold_ring_by_continuity, this needs no prior knowledge of
    nyquist_velocity -- fold-sized jumps are identified purely by comparison
    to the surrounding (mostly fold-free) gradient distribution, using a
    robust median/MAD outlier test rather than a fixed threshold.

    Caveat: integrating a gradient field only recovers Vr up to an unknown
    additive constant (a gradient carries no absolute-level information).
    This implementation anchors the reconstruction to the ring's own first
    (azimuth-sorted) raw value, so -- like unfold_ring_by_continuity -- it
    still can't detect a uniform whole-ring fold offset; if that anchor ray
    itself happens to be folded, the whole reconstruction inherits the
    offset. Gao et al. also low-pass filter the gradient field to suppress
    random noise (their eq. 12) -- omitted here, since smoothing the
    gradient before integrating would also smooth away real higher-
    wavenumber structure (e.g. the divergence signal EVAD needs).

    Returns (vr_unfolded, n_flagged_gradients).
    """
    az_deg = np.asarray(az_deg)
    vr_raw = np.asarray(vr_raw)

    order = np.argsort(az_deg % 360)
    valid_sorted = np.isfinite(vr_raw[order])
    orig_indices = order[valid_sorted]   # original ray index, azimuth-sorted, valid only
    az_valid = az_deg[orig_indices] % 360
    vr_valid = vr_raw[orig_indices].copy()

    n = len(vr_valid)
    if n < 2:
        return vr_raw.copy(), 0

    # azimuthal gradient between adjacent rays (Gao et al. 2004, eq. 11)
    dphi = np.maximum(np.diff(az_valid), 1e-6)  # guard against duplicate azimuths
    gradient = np.diff(vr_valid) / dphi

    # flag fold-sized outliers with a robust (median/MAD) test -- a fold
    # produces a gradient many times larger than the rest, regardless of the
    # (unknown here) Nyquist interval
    med = np.median(gradient)
    mad = np.median(np.abs(gradient - med))
    scale = 1.4826 * mad if mad > 0 else np.std(gradient)
    is_outlier = (
        np.abs(gradient - med) > outlier_factor * scale
        if scale > 0 else np.zeros(len(gradient), dtype=bool)
    )

    # replace flagged gradients with the local (non-flagged) median, matching
    # Gao et al.'s "rejected and replaced by an average of azimuthal
    # gradients from nearby data points"
    n_flagged = int(np.sum(is_outlier))
    if 0 < n_flagged < len(gradient):
        gradient = np.where(is_outlier, np.median(gradient[~is_outlier]), gradient)

    # reconstruct by integrating the (cleaned) gradient back into a velocity
    # curve, anchored to the ring's own first (sorted) raw value
    vr_unfolded_valid = np.empty(n)
    vr_unfolded_valid[0] = vr_valid[0]
    vr_unfolded_valid[1:] = vr_valid[0] + np.cumsum(gradient * dphi)

    result = vr_raw.copy()
    result[orig_indices] = vr_unfolded_valid
    return result, n_flagged

# --------

def per_sweep_vad_calculation(selected_sweeps, velocity_var, radar_instrument_agl_m, dt_geo, apply_dealiasing, dealiasing_method,
    n_harmonics, min_valid_rays):
    # VAD / EVAD settings
    # n_harmonics = 2          # 2 = VAD (Browning & Wexler, 1968), 3 = EVAD (Matejka & Srivastava, 1991)
    # min_valid_rays = 20
    
    # range limits (slant range, meters) -- excludes near-range gates (ground
    # clutter / cone-of-silence contamination) and far-range gates (beam
    # broadening, low SNR). Independent of elevation angle.
    range_min_m = 2125
    range_max_m = 20000
    
    # height limits (ARL, meters) -- bounds the analysis by actual height rather
    # than range, since a single range window maps to very different heights
    # depending on elevation angle. Keep roughly aligned with profile_heights_m's
    # span (defined later).
    height_min_m = 0.0
    # CHANGE HERE !!! height_max_m = 2000.0
    height_max_m = 9000.0
    
    results_by_sweep = {}
    
    for s in selected_sweeps:
        ds = dt_geo[s].ds
    
        az = ds["azimuth"].values          # (nrays,)
        vel = ds[velocity_var].values      # (nrays, ngates)
        rng = ds["range"].values           # (ngates,)
        height = ds["z"].values            # (nrays, ngates) -- height above radar antenna per gate (ARL)
        elev = ds["elevation"].values      # (nrays,) -- actual measured elevation per ray
    
        elev_mean = float(np.nanmean(elev))
        fixed_angle = float(ds["sweep_fixed_angle"].values)
        height_per_gate = np.nanmean(height, axis=0)  # (ngates,) -- monotonic with range for fixed elevation
    
        # nyquist_velocity is per-ray dimensioned in the file but assumed constant
        # (fixed-PRT scan) -- verified for this file. A genuinely staggered-PRT
        # sweep would have this vary per ray, which this scalar treatment doesn't
        # handle; the assertion catches that rather than silently using one value.
        nyquist_vals = np.unique(ds["nyquist_velocity"].values)
        assert len(nyquist_vals) == 1, (
            f"{s}: nyquist_velocity is not constant across rays -- likely a staggered-PRT "
            "sweep, which this simplified per-sweep dealiasing doesn't handle."
        )
        nyquist_velocity = float(nyquist_vals[0])
    
        n_gates = vel.shape[1]
    
        # range and height are both monotonically increasing with gate index, so
        # the gates satisfying both limits form one contiguous slice -- find it
        # with searchsorted instead of visiting (and rejecting) every gate in a
        # Python loop, which matters now with 1832 gates x 14+ sweeps.
        range_start = np.searchsorted(rng, range_min_m, side="left")
        range_stop = np.searchsorted(rng, range_max_m, side="right")
        height_start = np.searchsorted(height_per_gate, height_min_m, side="left")
        height_stop = np.searchsorted(height_per_gate, height_max_m, side="right")
        gate_start = max(range_start, height_start)
        gate_stop = min(range_stop, height_stop)
    
        def _skipped_result(reason):
            return {
                "valid": False,
                "reason": reason,
                "n_valid": np.nan,
                "az_coverage": np.nan,
                "max_gap": np.nan,
                "gap_start_deg": np.nan,
                "gap_end_deg": np.nan,
                "n_harmonics": n_harmonics,
            }
    
        ring_results = [_skipped_result("outside_range_or_height_limits") for _ in range(gate_start)]
    
        total_folded_rays = 0
    
        for g in range(gate_start, gate_stop):
            vr_ring = vel[:, g]
            n_folded = 0
    
            if apply_dealiasing:
                if dealiasing_method == "continuity":
                    vr_ring, n_folded = unfold_ring_by_continuity(az, vr_ring, nyquist_velocity)
                elif dealiasing_method == "gradient":
                    vr_ring, n_folded = unfold_ring_by_gradient(az, vr_ring)
                else:
                    raise ValueError(f"unknown dealiasing_method: {dealiasing_method!r}")
                total_folded_rays += n_folded
    
            res = compute_fourier_coefficients(
                az, vr_ring, n_harmonics, min_valid_rays
            )
            res["n_folded_rays"] = n_folded
            res["range"] = rng[g]
            # explicit ARL/AGL height reference, per Z-VAD's design goal of not
            # leaving this convention implicit (unlike RadxEVAD's undocumented
            # profile_min/max height parameters):
            #   height_arl_m -- Above Radar Level: raw beam height above the antenna
            #   height_agl_m -- Above Ground Level: height_arl_m + radar_instrument_agl_m
            res["height_arl_m"] = height_per_gate[g]
            res["height_agl_m"] = res["height_arl_m"] + radar_instrument_agl_m
            res["elevation_deg"] = elev_mean
            res["sweep_fixed_angle_deg"] = fixed_angle
            ring_results.append(res)
    
        for g in range(gate_stop, n_gates):
            res = _skipped_result("outside_range_or_height_limits")
            res["n_folded_rays"] = 0
            res["range"] = rng[g]
            res["height_arl_m"] = height_per_gate[g]
            res["height_agl_m"] = res["height_arl_m"] + radar_instrument_agl_m
            res["elevation_deg"] = elev_mean
            res["sweep_fixed_angle_deg"] = fixed_angle
            ring_results.append(res)
    
        results_by_sweep[s] = ring_results
    
        n_fit = sum(r["valid"] for r in ring_results)
    
        # summarize the auto-detected azimuth gap for this sweep (same for every
        # ring here since the mask is constant with range, but computed per-ring
        # in case it varies)
        gap_starts = [r["gap_start_deg"] for r in ring_results if np.isfinite(r["gap_start_deg"])]
        gap_ends = [r["gap_end_deg"] for r in ring_results if np.isfinite(r["gap_end_deg"])]
        gap_msg = ""
        if gap_starts:
            gap_msg = (
                f" -- detected azimuth gap ~{np.median(gap_starts):.1f} deg "
                f"to ~{np.median(gap_ends):.1f} deg"
            )
    
        # summarize the gap-derived max_wavenumber (Cha and Bell 2021, Table 2)
        # against the requested n_harmonics, so it's visible right alongside the
        # gap that caused it
        # r.get(...) is None both when the key is missing (gates skipped outside
        # range/height) and when it's explicitly None (rings rejected for
        # azimuth_gap_exceeds_180deg) -- np.isfinite(None) raises TypeError, so
        # the None check has to come first and short-circuit it.
        max_wavenumbers = [
            w for r in ring_results
            if (w := r.get("max_wavenumber")) is not None and np.isfinite(w)
        ]
        wavenumber_msg = ""
        if max_wavenumbers:
            lo, hi = int(min(max_wavenumbers)), int(max(max_wavenumbers))
            wavenumber_range = f"{lo}" if lo == hi else f"{lo}-{hi}"
            n_capped = sum(1 for w in max_wavenumbers if w < n_harmonics)
            capped_note = f", {n_capped}/{len(max_wavenumbers)} rings capped below it" if n_capped else ""
            wavenumber_msg = f" -- max_wavenumber {wavenumber_range} (n_harmonics={n_harmonics} requested{capped_note})"
    
        dealias_msg = ""
        if apply_dealiasing and gate_stop > gate_start:
            dealias_msg = f" -- unfolded {total_folded_rays} ray(s) via {dealiasing_method}"
    
        print(
            f"{s}: elevation ~{elev_mean:.3f} deg (fixed_angle {fixed_angle:.3f} deg) "
            f"-- fit {n_fit}/{gate_stop - gate_start} candidate rings "
            f"({gate_stop - gate_start}/{n_gates} gates evaluated){gap_msg}{wavenumber_msg}{dealias_msg}"
        )
    return results_by_sweep

# -----------


def wind_from_a1_b1(a1, b1, elevation_deg):
    """Horizontal wind speed/direction from the 1st Fourier harmonic.

    a1 and b1 are defined in compute_fourier_coefficients as the sin(phi) and
    cos(phi) coefficients respectively, so they map directly onto Browning &
    Wexler (1968)'s convention: a1 -> u (east-west), b1 -> v (north-south).
    This also matches Py-ART's vad_browning/_vad_calculation_b, where the
    sin(azimuth) coefficient (x_1) drives u and the cos(azimuth) coefficient
    (x_2) drives v.

    Returns u (east-west, m/s), v (north-south, m/s), speed (m/s), and
    direction (meteorological "from" convention, degrees clockwise from N).
    """
    theta = np.deg2rad(elevation_deg)
    cos_theta = np.cos(theta)
    u = a1 / cos_theta
    v = b1 / cos_theta
    speed = np.sqrt(u**2 + v**2)
    direction_from = (np.degrees(np.arctan2(u, v)) + 180.0) % 360.0
    return u, v, speed, direction_from

def ring_results_to_dataframe(ring_results, n_harmonics):
    rows = []
    for r in ring_results:
        row = {
            "range_m": r["range"],
            "height_arl_m": r["height_arl_m"],
            "height_agl_m": r["height_agl_m"],
            "elevation_deg": r["elevation_deg"],
            "sweep_fixed_angle_deg": r["sweep_fixed_angle_deg"],
            "valid": r["valid"],
            "reason": r["reason"],
            "n_valid": r["n_valid"],
            "az_coverage_deg": r["az_coverage"],
            "gap_start_deg": r["gap_start_deg"],
            "gap_end_deg": r["gap_end_deg"],
            "rmse": r.get("rmse", np.nan),
            "r2": r.get("r2", np.nan),
            "a0": r.get("a0", np.nan),
            "var_a0": r.get("var_a0", np.nan),
            "max_wavenumber": r.get("max_wavenumber", np.nan),
            "n_harmonics_fit": r.get("n_harmonics_fit", np.nan),
            "n_folded_rays": r.get("n_folded_rays", 0),
        }
        for n in range(1, n_harmonics + 1):
            row[f"a{n}"] = r.get(f"a{n}", np.nan)
            row[f"b{n}"] = r.get(f"b{n}", np.nan)

        # horizontal wind speed/direction from the 1st harmonic (requires a valid fit)
        if r["valid"]:
            u, v, speed, direction_from = wind_from_a1_b1(
                row["a1"], row["b1"], row["elevation_deg"]
            )
            row["u_wind_ms"] = u
            row["v_wind_ms"] = v
            row["wind_speed_ms"] = speed
            row["wind_dir_from_deg"] = direction_from
        else:
            row["u_wind_ms"] = np.nan
            row["v_wind_ms"] = np.nan
            row["wind_speed_ms"] = np.nan
            row["wind_dir_from_deg"] = np.nan

        rows.append(row)
    return pd.DataFrame(rows)

# --------


def print_coefficients(n_harmonics, selected_sweeps, sweep_tables):
    coeff_cols = ["a0"] + [c for n in range(1, n_harmonics + 1) for c in (f"a{n}", f"b{n}")]
    wind_cols = ["wind_speed_ms", "wind_dir_from_deg"]
    display_cols = ["range_m", "height_arl_m", "height_agl_m"] + coeff_cols + wind_cols + ["rmse", "r2"]
    
    for s in selected_sweeps:
        df = sweep_tables[s]
        valid_df = df[df["valid"]]
        elev_deg = df["elevation_deg"].iloc[0]
        fixed_angle_deg = df["sweep_fixed_angle_deg"].iloc[0]
    
        print(f"\n=== {s} (elevation ~{elev_deg:.3f} deg, fixed_angle {fixed_angle_deg:.3f} deg) ===")
        print(f"{len(valid_df)}/{len(df)} rings passed QC (range {df['range_m'].min():.0f}-{df['range_m'].max():.0f} m)")
    
        if valid_df.empty:
            print("(no rings passed QC)")
            continue
    
        print(valid_df[display_cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

# ------

def build_profile(sweep_tables, selected_sweeps, profile_heights_m, fields, height_col, style):
    print(" IN build_profile: fields = ", fields)
    print(" IN build_profile: sweep_tables = \n", sweep_tables)

    if style == "per_gate":
        # pool every valid ring from every sweep into one flat set, sorted by
        # height, then linearly interpolate each field onto the fixed levels
        all_df = pd.concat(
            [sweep_tables[s][sweep_tables[s]["valid"]] for s in selected_sweeps],
            ignore_index=True,
        )
        all_df = all_df.sort_values(height_col)
        profile = {height_col: profile_heights_m}
        for f in fields:
            profile[f] = np.interp(
                profile_heights_m, all_df[height_col], all_df[f], left=np.nan, right=np.nan
            )
        return pd.DataFrame(profile)

    elif style == "per_ring":
        # interpolate each sweep's own valid rings onto the fixed height levels
        # independently first, then average across sweeps at each level
        per_sweep_interp = {f: [] for f in fields}
        for s in selected_sweeps:
            df = sweep_tables[s]
            valid_df = df[df["valid"]].sort_values(height_col)
            #if len(valid_df) < 2:
            #    continue
            for f in fields:
                per_sweep_interp[f].append(
                    np.interp(
                        profile_heights_m, valid_df[height_col], valid_df[f],
                        left=np.nan, right=np.nan,
                    )
                )
        # print("per_sweep_interp = ", per_sweep_interp)
        profile = {height_col: profile_heights_m}
        for f in fields:
            #if (len(per_sweep_interp[f]) > 0):
            profile[f] = np.nanmean(np.vstack(per_sweep_interp[f]), axis=0)
            #else:
            #    profile[f] = per_sweep_interp[f]

        # print("profile = ", profile)
 
        return pd.DataFrame(profile)

    else:
        raise ValueError(f"unknown profile_style: {style!r}")

def icao_density(height_arl_m):
    """ICAO standard atmosphere density (kg/m^3), troposphere formula.

    Matches RadxEvad.cc's _loadProfile(), which evaluates the ICAO standard
    atmosphere at midHt (height above the radar, ARL) directly -- not AMSL.
    Replicated as-is here for fidelity to the reference implementation.
    """
    T0 = 288.15       # K, sea-level standard temperature
    p0 = 101325.0     # Pa, sea-level standard pressure
    L = 0.0065        # K/m, temperature lapse rate
    g = 9.80665       # m/s^2
    M = 0.0289644     # kg/mol, molar mass of dry air
    R_univ = 8.3144598  # J/(mol K)
    R_specific = 287.058  # J/(kg K)

    T = T0 - L * height_arl_m
    p = p0 * (T / T0) ** (g * M / (R_univ * L))
    return p / (R_specific * T)

# --- add elevStar, YY, elev_coeff to each sweep's ring table ---
def add_evad_columns(df, elevation_deg, PSEUDO_EARTH_DIAM_KM):
    df = df.copy()
    range_m = df["range_m"].values
    range_km = range_m / 1000.0
    elev_star_deg = elevation_deg + (range_km / PSEUDO_EARTH_DIAM_KM) * (180.0 / np.pi)
    elev_star_rad = np.deg2rad(elev_star_deg)

    df["elev_star_deg"] = elev_star_deg
    df["YY"] = (2.0 * df["a0"].values) / (range_m * np.cos(elev_star_rad))
    df["elev_coeff"] = (2.0 * np.sin(elev_star_rad)) / (range_m * np.cos(elev_star_rad))
    return df

# ---------

def compute_layer_divergence_wp(valid_rings_df, layer_center, half_width):
    """Weighted 2-parameter regression for D and Wp within one height layer.

    Matches RadxEvad.cc's _computeDivergence() (lines 1694-1835): pools every
    valid ring (any sweep) within [layer_center - half_width, layer_center +
    half_width), weights each by (range^2 * cos(elevStar)^2) / (4*var_a0*n_k),
    and solves the weighted normal equations for D (constant term) and Wp
    (elev_coeff term). Requires >= 3 rings in the layer.
    """
    lower = layer_center - half_width
    upper = layer_center + half_width
    layer = valid_rings_df[
        (valid_rings_df["height_arl_m"] >= lower) & (valid_rings_df["height_arl_m"] < upper)
    ]

    empty = dict(div=np.nan, wp=np.nan, var_div=np.nan, rms_div=np.nan,
                 var_rho_div=np.nan, rms_rho_div=np.nan, rho=np.nan, n_rings=len(layer))
    if len(layer) < 3:
        return empty

    # n_k: number of rings in this layer that share the same sweep as each ring
    sweep_counts = layer["sweep"].value_counts()
    n_k = layer["sweep"].map(sweep_counts).values

    range_m = layer["range_m"].values
    elev_star_rad = np.deg2rad(layer["elev_star_deg"].values)
    var_a0 = layer["var_a0"].values
    YY = layer["YY"].values
    g1 = layer["elev_coeff"].values
    g0 = np.ones_like(g1)

    weight = (range_m**2 * np.cos(elev_star_rad)**2) / (4.0 * var_a0 * n_k)

    PP = np.zeros((2, 2))
    qq = np.zeros(2)
    for w_i, g0_i, g1_i, Y_i in zip(weight, g0, g1, YY):
        gg = np.array([g0_i, g1_i])
        PP += w_i * np.outer(gg, gg)
        qq += w_i * gg * Y_i

    try:
        PP_inv = np.linalg.inv(PP)
    except np.linalg.LinAlgError:
        return empty

    pp = PP_inv @ qq
    div, wp = pp[0], pp[1]

    y_est = pp[0] * g0 + pp[1] * g1
    y_err = YY - y_est
    sum_error_num = np.sum(weight * y_err**2)
    sum_error_denom = np.sum(1.0 / n_k)
    denom = max(sum_error_denom - 2.0, 1.0)
    div_s2 = sum_error_num / denom

    rho = icao_density(layer_center)
    var_rho_div = rho**2 * div_s2 * PP_inv[1, 1]

    return dict(
        div=div, wp=wp, var_div=div_s2, rms_div=np.sqrt(div_s2),
        var_rho_div=var_rho_div, rms_rho_div=np.sqrt(var_rho_div),
        rho=rho, n_rings=len(layer),
    )

# -------------


def compute_vertical_velocity(div_arr, rho_arr, var_rho_div_arr, dz, ibot, itop, w_top=0.0):
    """Variational adjustment + downward integration for w.

    Matches RadxEvad.cc's _computeVertVel() (lines 1937-1974) exactly,
    including its sign convention: divergence is adjusted (eq. 21) so the
    net mass flux between w_top and the ground matches the boundary
    condition, weighted by each layer's own var(rho*D); then the adjusted
    divergence is integrated to get w (eq. 22).
    """
    n = len(div_arr)
    div_prime = np.full(n, np.nan)
    w_arr = np.full(n, np.nan)

    if ibot is None:
        return div_prime, w_arr

    rho_top = rho_arr[itop]

    flux = 0.0
    sum_var_rho_d = 0.0
    for ii in range(ibot, itop + 1):
        flux += rho_arr[ii] * div_arr[ii] * dz
        sum_var_rho_d += var_rho_div_arr[ii] * dz

    for ii in range(ibot, itop + 1):
        correction = (1.0 / rho_arr[ii]) * (var_rho_div_arr[ii] / sum_var_rho_d) * (rho_top * w_top + flux)
        div_prime[ii] = div_arr[ii] - correction

    sum_w = 0.0
    for ii in range(ibot, itop + 1):
        sum_w += rho_arr[ii] * div_prime[ii] * dz
        w_arr[ii] = (1.0 / rho_arr[ii]) * -1.0 * sum_w

    return div_prime, w_arr

def build_profile_radxevad_style(sweep_tables, selected_sweeps, z_want, delta_ht,
                                  height_col="height_arl_m"):
    """Pooled bin-average with nearest-neighbor fallback, matching RadxEvad.cc's
    _loadProfile() exactly: every valid ring from every selected sweep is
    pooled into one list sorted by height. For each target level, average
    u/v of every ring within +/-delta_ht/2; if none fall in that window,


    fall back to linearly interpolating between the single nearest ring
    below and the single nearest ring above (pooled across all sweeps).
    """
    pooled = pd.concat(
        [sweep_tables[s][sweep_tables[s]["valid"]] for s in selected_sweeps],
        ignore_index=True,
    ).sort_values(height_col).reset_index(drop=True)

    heights = pooled[height_col].values
    uu = pooled["u_wind_ms"].values
    vv = pooled["v_wind_ms"].values

    z_want = np.asarray(z_want, dtype=float)
    profile_u = np.full(len(z_want), np.nan)
    profile_v = np.full(len(z_want), np.nan)

    for i, mid_ht in enumerate(z_want):
        lower = mid_ht - delta_ht / 2.0
        upper = mid_ht + delta_ht / 2.0
        in_window = (heights >= lower) & (heights < upper)

        if in_window.any():
            profile_u[i] = np.mean(uu[in_window])
            profile_v[i] = np.mean(vv[in_window])
            continue

        # fall back to nearest ring below and nearest ring above (pooled)
        below_idx = np.where(heights <= mid_ht)[0]
        above_idx = np.where(heights >= mid_ht)[0]
        if len(below_idx) == 0 or len(above_idx) == 0:
            continue  # can't bracket the target height -- leave as NaN

        i_below, i_above = below_idx[-1], above_idx[0]
        ht_below, ht_above = heights[i_below], heights[i_above]

        if ht_below == ht_above:
            profile_u[i] = uu[i_below]
            profile_v[i] = vv[i_below]
            continue

        ht_diff_below = mid_ht - ht_below
        ht_diff_above = ht_above - mid_ht
        ht_diff_total = ht_diff_below + ht_diff_above
        frac_below = ht_diff_below / ht_diff_total
        frac_above = ht_diff_above / ht_diff_total

        # RadxEvad.cc's weighting: the closer point gets the larger fraction
        profile_u[i] = uu[i_below] * frac_above + uu[i_above] * frac_below
        profile_v[i] = vv[i_below] * frac_above + vv[i_above] * frac_below

    profile = pd.DataFrame({height_col: z_want, "u_wind_ms": profile_u, "v_wind_ms": profile_v})
    profile["wind_speed_ms"] = np.sqrt(profile["u_wind_ms"] ** 2 + profile["v_wind_ms"] ** 2)
    profile["wind_dir_from_deg"] = (
        np.degrees(np.arctan2(profile["u_wind_ms"], profile["v_wind_ms"])) + 180.0
    ) % 360.0
    return profile


# define the variable name for the velocity field you want to extract
# height of the radar antenna above ground level, in meters -- set this to the
# actual instrument height for the platform/site being processed. NOT read from
# the file's altitude_agl variable, which is an unpopulated placeholder here.
#  dealiasing_method = "continuity"  # "continuity" or "gradient" -- see markdown above
def zvad(filename, 
    velocity_var, 
    zlevels,                           # np.arange(55.0, 1750.0, 20)  # <-- set by user, ARL
    radar_instrument_agl_m = 0.0, 
    profile_style = "per_ring",        # "per_ring" (RadxEVAD-style) or "per_gate" (Py-ART-style)
    height_col = "height_agl_m",       # ARL by default -- see note above before switching to AGL
    w_at_top_level = 0.0,              #  0.0  # <-- set by user; boundary condition at the top of the analysis (m/s)
    apply_dealiasing = False, 
    dealiasing_method = "continuity",
    ): 

    dt = retrieve_datatree_from_file(filename, velocity_var)

    # list the sweep names in the DataTree object
    sweep_names = [n for n in dt.children if n.startswith("sweep_")]
    print(sweep_names)  # ['sweep_0', 'sweep_1', ..., 'sweep_15']
    
    # define the variable name for the velocity field you want to extract
    # velocity_var = "Edc_VEL"  # or "c_VEL" / "Edc_VEL" if you want the corrected field
    # extract the velocity data for the selected sweeps into a dictionary
    selected_sweeps = sweep_names  #  ["sweep_0", "sweep_1", "sweep_2"]
    velocities = {s: dt[s][velocity_var] for s in selected_sweeps}
    
    # check for fill values / NaNs from the mask 
    print(velocities["sweep_0"].isnull().sum().item(), "masked gates out of", velocities["sweep_0"].size)
    
    # check the actual elevation angle for each of these sweeps
    for s in selected_sweeps:                       # ["sweep_0", "sweep_1", "sweep_2"]:
        print(s, dt[s]["sweep_fixed_angle"].values)

    # profiles : dict[str, pandas.DataFrame]
    #     Mapping of a label to a profile DataFrame containing height_col,
    #     wind_speed_ms, and wind_dir_from_deg -- i.e. the output of
    #     build_profile(), build_profile_balanced_window(), or
    #     build_profile_radxevad_style().

    # for label, df in profiles.items():
    #    ax_speed.plot(df["wind_speed_ms"], df[height_col], marker="o", label=label)
    #    ax_dir.plot(df["wind_dir_from_deg"], df[height_col], marker="o", label=label)


    # if (0):
    # inspect what's actually in this volume
    # sweep_summary = list_sweep_elevations(dt)
    # print(sweep_summary.to_string(index=False))
    
    # automatically deduplicate repeated/near-duplicate elevation angles, then use
    # ALL of them for the analysis -- overrides the 3-sweep selected_sweeps set
    # above. More sweeps means more independent elevation angles per height layer
    # for the EVAD divergence regression (closer to the paper's recommended >=20),
    # and the higher-elevation sweeps here (up to ~19.5deg) reach the profile's
    # target heights at much shorter range than the original 3 low-elevation
    # sweeps did, easing the range_max_m tuning needed earlier.
    # deduped_sweeps = select_unique_elevation_sweeps(dt, tolerance_deg=0.2)
    # print(f"\ndeduplicated sweep list ({len(deduped_sweeps)} of {len(sweep_summary)}): {deduped_sweeps}")
    
    # selected_sweeps = deduped_sweeps
    # print(f"\nselected_sweeps now set to all {len(selected_sweeps)} deduplicated sweeps")


    site_altitude_captured = None
    site_altitude_captured, dt = georef_gate_height_per_sweep(dt, site_altitude_captured)

    site_altitude_m = site_altitude_captured  # real site altitude AMSL, kept for reference only 
    print(f"site altitude (AMSL, not fed into georeferencing): {site_altitude_m:.2f} m")
    
    # georeference adds x, y, z as coordinates to every sweep group
    # (z is now beam-height-above-the-instrument, since altitude was zeroed above)
    dt_geo = dt.xradar.georeference()
    
    # confirm z (gate height) is now present on a sweep
    print(dt_geo["sweep_0"].ds[["azimuth", "range", "z"]])

    print("HERE ==========> \n")

    # height of the radar antenna above ground level, in meters -- set this to the
    # actual instrument height for the platform/site being processed. NOT read from
    # the file's altitude_agl variable, which is an unpopulated placeholder here.
    # radar_instrument_agl_m = 35.0  # <-- set by user
    
    # apply_dealiasing = False  # set False to skip this step entirely
    dealiasing_method = "continuity"  # "continuity" or "gradient" -- see markdown above

    n_harmonics = 2          # 2 = VAD (Browning & Wexler, 1968), 3 = EVAD (Matejka & Srivastava, 1991)
    min_valid_rays = 20
    results_by_sweep = per_sweep_vad_calculation(selected_sweeps, velocity_var, radar_instrument_agl_m, dt_geo,
        apply_dealiasing, dealiasing_method, n_harmonics, min_valid_rays)

    sweep_tables = {
        s: ring_results_to_dataframe(rr, n_harmonics) for s, rr in results_by_sweep.items()
    }

    # preview the valid rings for the first selected sweep
    sweep_tables[selected_sweeps[0]][sweep_tables[selected_sweeps[0]]["valid"]].head(10)

    print_coefficients(n_harmonics, selected_sweeps, sweep_tables)

    # profile_heights_m is ARL by default (matched against height_arl_m, see
    # markdown above) -- switch height_col to "height_agl_m" if you want AGL
    # values instead.
    #
    # 55-1750 m ARL, ~20 m spacing (bottom level = 90 m AGL with 
    # radar_instrument_agl_m=35.0).
    profile_heights_m = radar_instrument_agl_m + zlevels   #   np.arange(55.0, 1750.0, 20)  # <-- set by user, ARL
    # profile_style = "per_ring"  # "per_ring" (RadxEVAD-style) or "per_gate" (Py-ART-style)
    height_col = "height_agl_m"  # ARL by default -- see note above before switching to AGL
    
    profile_fields = (
        ["a0"] + [c for n in range(1, n_harmonics + 1) for c in (f"a{n}", f"b{n}")]
        + ["u_wind_ms", "v_wind_ms"]
    )

    print("Good to  HERE --> \n")

    # build_profile(sweep_tables, selected_sweeps, profile_heights_m, fields, height_col, style)
    vad_profile = build_profile(
        sweep_tables, selected_sweeps, profile_heights_m, profile_fields, height_col, profile_style
    )
    
    # recompute speed/direction from the interpolated u/v (not interpolated directly --
    # direction is circular and can't be linearly averaged/interpolated safely)
    vad_profile["wind_speed_ms"] = np.sqrt(vad_profile["u_wind_ms"] ** 2 + vad_profile["v_wind_ms"] ** 2)
    vad_profile["wind_dir_from_deg"] = (
        np.degrees(np.arctan2(vad_profile["u_wind_ms"], vad_profile["v_wind_ms"])) + 180.0
    ) % 360.0
    
    vad_profile     
    
    # --- constants matching RadxEvad.cc exactly ---
    PSEUDO_EARTH_DIAM_KM = 17066.0  # RadxEvad.cc: pseudoEarthDiamKm
    
    # --- constants matching RadxEvad.cc exactly ---
    PSEUDO_EARTH_DIAM_KM = 17066.0  # RadxEvad.cc: pseudoEarthDiamKm

    for s in selected_sweeps:
        elev_deg = sweep_tables[s]["elevation_deg"].iloc[0]
        sweep_tables[s] = add_evad_columns(sweep_tables[s], elev_deg, PSEUDO_EARTH_DIAM_KM)
    
    # pool every valid ring from every selected sweep, tagged by sweep, for the
    # layer-based divergence/Wp regression
    all_rings_df = pd.concat(
        [sweep_tables[s].assign(sweep=s) for s in selected_sweeps], ignore_index=True
    )
    valid_rings_df = all_rings_df[all_rings_df["valid"]].copy()
    
    print(f"{len(valid_rings_df)} valid rings pooled across {len(selected_sweeps)} sweeps "
          f"for divergence/Wp layer analysis")


    # divergence-layer half-width = profile_delta_ht (double the wind-profile
    # interpolation window), matching RadxEvad.cc's default (non-data-driven) spacing
    profile_delta_ht_m = profile_heights_m[1] - profile_heights_m[0]
    
    layer_rows = [] 
    for ht in profile_heights_m:
        res = compute_layer_divergence_wp(valid_rings_df, ht, profile_delta_ht_m)
        res["height_arl_m"] = ht 
        layer_rows.append(res)
    
    layer_df = pd.DataFrame(layer_rows).set_index("height_arl_m", drop=False).sort_index()
    n_layers_with_data = layer_df["div"].notna().sum()
    print(f"{n_layers_with_data}/{len(layer_df)} layers have >=3 rings for a D/Wp solution")
    layer_df

    # interpolate div/wp/var_div/var_rho_div across layers with too few rings,
    # strictly between the first and last layer that has a solution -- matches
    # RadxEvad.cc's _interpDivergence() (no extrapolation beyond ibot/itop)
    interp_cols = ["div", "wp", "var_div", "var_rho_div"]
    valid_layer_mask = layer_df["div"].notna().values
    
    if valid_layer_mask.any():
        ibot = np.argmax(valid_layer_mask)
        itop = len(valid_layer_mask) - 1 - np.argmax(valid_layer_mask[::-1])
    
        heights = layer_df["height_arl_m"].values
        for col in interp_cols:
            vals = layer_df[col].values.copy()
            known = np.isfinite(vals)
            # only fill gaps strictly within [ibot, itop]
            fill_mask = ~known.copy()
            fill_mask[:ibot] = False
            fill_mask[itop + 1:] = False
            if fill_mask.any() and known.sum() >= 2:
                vals[fill_mask] = np.interp(heights[fill_mask], heights[known], vals[known])
                layer_df[col] = vals
    
        layer_df["rms_div"] = np.sqrt(layer_df["var_div"])
        layer_df["rms_rho_div"] = np.sqrt(layer_df["var_rho_div"])
    
        # rho must also be available at every layer within [ibot, itop] for the
        # mass-continuity integration, even where div/wp came from interpolation
        layer_df["rho"] = layer_df["rho"].where(
            layer_df["rho"].notna(), icao_density(layer_df["height_arl_m"])
        )
    else:
        ibot = itop = None
    
    print(f"divergence layers with a solution (direct or interpolated): "
          f"{layer_df['div'].notna().sum()}/{len(layer_df)}")
    if ibot is not None:
        print(f"integration bounds: {heights[ibot]:.1f} to {heights[itop]:.1f} m ARL")

    w_at_top_level = 0.0  # <-- set by user; boundary condition at the top of the analysis (m/s)
    dz_m = profile_delta_ht_m  # layer thickness for the integration
    
    div_prime, w_arr = compute_vertical_velocity(
        layer_df["div"].values, layer_df["rho"].values, layer_df["var_rho_div"].values,
        dz_m, ibot, itop, w_top=w_at_top_level,
    )
    layer_df["div_prime"] = div_prime
    layer_df["w"] = w_arr
    
    display_cols = ["height_arl_m", "n_rings", "div", "rms_div", "wp", "div_prime", "w"] 
    print(layer_df[display_cols].to_string(index=False, float_format=lambda x: f"{x:.3e}"))
# ------

    # delta_ht here matches the wind-profile interpolation window (not the wider
    # divergence-layer window) -- i.e. profile_delta_ht_m, RadxEvad.cc's default spacing
    radxevad_style_profile = build_profile_radxevad_style(
        sweep_tables, selected_sweeps, profile_heights_m, delta_ht=profile_delta_ht_m,
        height_col=height_col,
    )
    print("RETURN THIS??? YES! ")
    print(radxevad_style_profile)

    # return u, v
    return radxevad_style_profile["height_agl_m"], radxevad_style_profile["u_wind_ms"], radxevad_style_profile["v_wind_ms"] 


# filename = "RadxVolumeCanonicalSin.nc"
# velocity_var = "VEL"
# radar_instrument_agl_m = 0.0
# zlevels = np.arange(100, 5000, 100)   # np.arange(55.0, 1750.0, 20)  # <-- set by user, ARL
# 
# # [uu, vv, ???]  = zvad(filename)
# # common API:  (radar_1sweep, "VEL", z_want=zlevels)
# zvad_height, zvad_u, zvad_v = zvad(filename, 
#     velocity_var, 
#     zlevels,   
#     radar_instrument_agl_m, 
#     profile_style = "per_gate",        # "per_ring" (RadxEVAD-style) or "per_gate" (Py-ART-style)
#     height_col = "height_agl_m",       # ARL by default -- see note above before switching to AGL
#     w_at_top_level = 0.0,                    #  0.0  # <-- set by user; boundary condition at the top of the analysis (m/s)
#     apply_dealiasing = False, 
#     dealiasing_method = "continuity",  # "continutity" or "??"
#     )
# 
# print(zvad_height, zvad_u, zvad_v)
