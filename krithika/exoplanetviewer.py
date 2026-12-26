import gzip
import os
import re
from datetime import datetime
from pathlib import Path

import numpy as np

from ._lazy import LazyImport

pd = LazyImport('pandas')
requests = LazyImport('requests')

PLANETS_URL = 'https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select+*+from+pscomppars&format=csv'
JWST_URL = 'https://www.stsci.edu/~nnikolov/TrExoLiSTS/JWST/03_trexolists_extended.csv'

PLANET_PAGE = 'https://exoplanetarchive.ipac.caltech.edu/overview/'
PROGRAM_PAGE = 'https://www.stsci.edu/jwst/science-execution/program-information?id='

PLANETS_FILE = 'pscomppars.csv.gz'
JWST_FILE = 'trexolists_extended.csv.gz'

# Labels and units of the parameters (from the TAP_SCHEMA of the NASA Exoplanet Archive). The menus of the viewer follow
# this order. Columns that are not listed here (e.g., added to the archive later) are still available, with their raw names.
LABELS = {
    # Planet
    'pl_orbper': ('Orbital Period', 'days'),
    'pl_rade': ('Planet Radius', 'R⊕'),
    'pl_radj': ('Planet Radius', 'RJup'),
    'pl_bmasse': ('Planet Mass or M sin i', 'M⊕'),
    'pl_bmassj': ('Planet Mass or M sin i', 'MJup'),
    'pl_masse': ('Planet Mass', 'M⊕'),
    'pl_massj': ('Planet Mass', 'MJup'),
    'pl_msinie': ('Planet M sin i', 'M⊕'),
    'pl_msinij': ('Planet M sin i', 'MJup'),
    'pl_cmasse': ('Planet M sin i / sin i', 'M⊕'),
    'pl_cmassj': ('Planet M sin i / sin i', 'MJup'),
    'pl_bmassprov': ('Planet Mass Provenance', ''),
    'pl_dens': ('Planet Density', 'g/cm³'),
    'pl_eqt': ('Equilibrium Temperature', 'K'),
    'pl_insol': ('Insolation Flux', 'S⊕'),
    'pl_orbsmax': ('Semi-Major Axis', 'au'),
    'pl_orbeccen': ('Eccentricity', ''),
    'pl_orbincl': ('Inclination', 'deg'),
    'pl_orblper': ('Argument of Periastron', 'deg'),
    'pl_orbtper': ('Epoch of Periastron', 'days'),
    'pl_orbtper_systemref': ('Epoch of Periastron Time System', ''),
    'pl_rvamp': ('Radial Velocity Amplitude', 'm/s'),
    'pl_trandep': ('Transit Depth', '%'),
    'pl_trandur': ('Transit Duration', 'hours'),
    'pl_tranmid': ('Transit Midpoint', 'days'),
    'pl_tranmid_systemref': ('Transit Midpoint Time System', ''),
    'pl_occdep': ('Occultation Depth', '%'),
    'pl_ratror': ('Planet-to-Star Radius Ratio', ''),
    'pl_ratdor': ('Semi-Major Axis / Stellar Radius', ''),
    'pl_imppar': ('Impact Parameter', ''),
    'pl_projobliq': ('Projected Obliquity', 'deg'),
    'pl_trueobliq': ('True Obliquity', 'deg'),
    'pl_tsm': ('Transmission Spectroscopy Metric', ''),
    'pl_esm': ('Emission Spectroscopy Metric', ''),
    'pl_angsep': ('Angular Separation', 'mas'),
    # Star
    'st_teff': ('Stellar Effective Temperature', 'K'),
    'st_rad': ('Stellar Radius', 'R☉'),
    'st_mass': ('Stellar Mass', 'M☉'),
    'st_met': ('Stellar Metallicity', 'dex'),
    'st_metratio': ('Stellar Metallicity Ratio', ''),
    'st_logg': ('Stellar Surface Gravity', 'log cm/s²'),
    'st_lum': ('Stellar Luminosity', 'log L☉'),
    'st_dens': ('Stellar Density', 'g/cm³'),
    'st_age': ('Stellar Age', 'Gyr'),
    'st_rotp': ('Stellar Rotation Period', 'days'),
    'st_vsin': ('Stellar v sin i', 'km/s'),
    'st_radv': ('Systemic Radial Velocity', 'km/s'),
    'st_log_rhk': ("Stellar log R'HK", ''),
    'st_spectype': ('Spectral Type', ''),
    # System
    'sy_dist': ('Distance', 'pc'),
    'sy_plx': ('Parallax', 'mas'),
    'sy_pnum': ('Number of Planets', ''),
    'sy_snum': ('Number of Stars', ''),
    'sy_mnum': ('Number of Moons', ''),
    'cb_flag': ('Circumbinary Flag', ''),
    'sy_vmag': ('V (Johnson) Magnitude', ''),
    'sy_bmag': ('B (Johnson) Magnitude', ''),
    'sy_icmag': ('I (Cousins) Magnitude', ''),
    'sy_jmag': ('J (2MASS) Magnitude', ''),
    'sy_hmag': ('H (2MASS) Magnitude', ''),
    'sy_kmag': ('Ks (2MASS) Magnitude', ''),
    'sy_gaiamag': ('Gaia Magnitude', ''),
    'sy_tmag': ('TESS Magnitude', ''),
    'sy_kepmag': ('Kepler Magnitude', ''),
    'sy_umag': ('u (Sloan) Magnitude', ''),
    'sy_gmag': ('g (Sloan) Magnitude', ''),
    'sy_rmag': ('r (Sloan) Magnitude', ''),
    'sy_imag': ('i (Sloan) Magnitude', ''),
    'sy_zmag': ('z (Sloan) Magnitude', ''),
    'sy_w1mag': ('W1 (WISE) Magnitude', ''),
    'sy_w2mag': ('W2 (WISE) Magnitude', ''),
    'sy_w3mag': ('W3 (WISE) Magnitude', ''),
    'sy_w4mag': ('W4 (WISE) Magnitude', ''),
    'sy_pm': ('Total Proper Motion', 'mas/yr'),
    'sy_pmra': ('Proper Motion (RA)', 'mas/yr'),
    'sy_pmdec': ('Proper Motion (Dec)', 'mas/yr'),
    'ra': ('RA', 'deg'),
    'dec': ('Dec', 'deg'),
    'glon': ('Galactic Longitude', 'deg'),
    'glat': ('Galactic Latitude', 'deg'),
    'elon': ('Ecliptic Longitude', 'deg'),
    'elat': ('Ecliptic Latitude', 'deg'),
    # Discovery
    'disc_year': ('Discovery Year', ''),
    'discoverymethod': ('Discovery Method', ''),
    'disc_facility': ('Discovery Facility', ''),
    'disc_telescope': ('Discovery Telescope', ''),
    'disc_instrument': ('Discovery Instrument', ''),
    'disc_locale': ('Discovery Locale', ''),
    'disc_pubdate': ('Discovery Publication Date', ''),
    'pl_controv_flag': ('Controversial Flag', ''),
    'tran_flag': ('Detected by Transits', ''),
    'rv_flag': ('Detected by Radial Velocities', ''),
    'ima_flag': ('Detected by Imaging', ''),
    'micro_flag': ('Detected by Microlensing', ''),
    'ast_flag': ('Detected by Astrometry', ''),
    'ttv_flag': ('Transit Timing Variations', ''),
    'etv_flag': ('Detected by Eclipse Timing Variations', ''),
    'obm_flag': ('Detected by Orbital Brightness Modulations', ''),
    'ptv_flag': ('Detected by Pulsation Timing Variations', ''),
    'pul_flag': ('Detected by Pulsar Timing Variations', ''),
    'dkin_flag': ('Detected by Disk Kinematics', ''),
    # Available observations
    'jwst_status': ('JWST Status', ''),
    'jwst_nobs': ('JWST Observations Taken', ''),
    'jwst_modes': ('JWST Modes and Program IDs', ''),
    'pl_nobs_jwst_tran': ('JWST Transits (NASA archive)', ''),
    'pl_nobs_jwst_e': ('JWST Eclipses (NASA archive)', ''),
    'pl_nobs_jwst_pc': ('JWST Phase Curves (NASA archive)', ''),
    'pl_nobs_jwst_di': ('JWST Direct Imaging (NASA archive)', ''),
    'pl_ntranspec': ('Number of Transmission Spectra', ''),
    'pl_nespec': ('Number of Eclipse Spectra', ''),
    'pl_ndispec': ('Number of Direct Imaging Spectra', ''),
    'st_nphot': ('Number of Photometric Time Series', ''),
    'st_nrvc': ('Number of Radial Velocity Time Series', ''),
    'st_nspec': ('Number of Stellar Spectra', ''),
    'pl_nnotes': ('Number of Notes', ''),
    # Names
    'pl_name': ('Planet Name', ''),
    'hostname': ('Host Name', ''),
    'pl_letter': ('Planet Letter', ''),
    'hd_name': ('HD ID', ''),
    'hip_name': ('HIP ID', ''),
    'tic_id': ('TIC ID', ''),
    'gaia_dr2_id': ('Gaia DR2 ID', ''),
    'gaia_dr3_id': ('Gaia DR3 ID', ''),
    'gaia_dr4_id': ('Gaia DR4 ID', ''),
}

# Internal bookkeeping of the archive (database keys, duplicates and unit vectors): not useful for plotting
_HIDDEN = {'systemid', 'objectid', 'hostid', 'disc_refid', 'disc_refname', 'disc_method', 'sy_name', 'htm20', 'x', 'y', 'z'}
_NOT_LOADED = re.compile(r'(format|symerr|_solnid|str)$')
_SUFFIXES = {'err1': 'upper uncertainty', 'err2': 'lower uncertainty', 'lim': 'limit flag'}

# Status of the JWST observations: withdrawn, skipped, and failed observations are in neither of the two
_JWST_OBSERVED = {'Archived', 'Executed'}
_JWST_PLANNED = {'Scheduled', 'Flight Ready', 'Implementation'}

NUMERIC_OPERATORS = {'<': np.less, '≤': np.less_equal, '>': np.greater, '≥': np.greater_equal,
                     '=': np.equal, '≠': np.not_equal,
                     'between': lambda values, limits: (values >= min(limits)) & (values <= max(limits))}
TEXT_OPERATORS = ('is', 'is not', 'contains')
_ALIASES = {'<=': '≤', '>=': '≥', '==': '=', '!=': '≠'}


class DownloadCancelled(Exception):
    """Raised when the user closes the viewer during a download."""


# ----------------------------------------------------
# Names of the parameters
# ----------------------------------------------------
def _split_suffix(column):
    """Split, e.g., ``pl_radeerr1`` in ``('pl_rade', 'upper uncertainty')``."""
    for suffix, meaning in _SUFFIXES.items():
        if column.endswith(suffix) and column not in LABELS:
            return column[:-len(suffix)], meaning
    return column, None


def parameter_label(column, unit=True):
    """Readable name of a column of the table, e.g., ``Orbital Period [days]``."""
    base, meaning = _split_suffix(column)
    name, units = LABELS.get(base, (base, ''))
    if meaning is not None:
        name += ', ' + meaning
        units = '' if meaning == 'limit flag' else units
    return name + ' [' + units + ']' if unit and units else name


def available_parameters(data):
    """List the columns that can be used in the viewer: main parameters first, then their uncertainties."""
    usable = [c for c in data.columns if c not in _HIDDEN and data[c].notna().any()]
    order = {c: i for i, c in enumerate(LABELS)}
    main = [c for c in usable if _split_suffix(c)[1] is None]
    extra = [c for c in usable if _split_suffix(c)[1] is not None]
    main.sort(key=lambda c: order.get(c, len(order)))
    extra.sort(key=lambda c: order.get(_split_suffix(c)[0], len(order)))
    return main + extra


def is_numeric(data, column):
    """Whether a column has numbers (or text)."""
    return pd.api.types.is_numeric_dtype(data[column])


# ----------------------------------------------------
# Download and cache
# ----------------------------------------------------
def default_cache_dir():
    """Folder where the tables are cached."""
    return Path.home() / '.krithika' / 'exoplanets'


def _download(url, path, read, progress, cancelled):
    """Download a csv file; the file at ``path`` is replaced only if the new one is complete and readable."""
    part = path.with_name(path.name + '.part')
    try:
        with requests.get(url, stream=True, timeout=(20, 180)) as response:
            response.raise_for_status()
            size = 0
            with gzip.open(part, 'wb', compresslevel=4) as f:
                for chunk in response.iter_content(chunk_size=2**18):
                    if cancelled():
                        raise DownloadCancelled()
                    f.write(chunk)
                    size += len(chunk)
                    progress(size)
        read(part)
        os.replace(part, path)
    finally:
        if part.exists():
            part.unlink()


def update_cache(cache_dir, progress=lambda name, size: None, cancelled=lambda: False):
    """Download both of the tables. If a download fails, the cached version of that table is kept.

    Parameters
    ----------
    cache_dir : str or Path
        Folder to save the tables.
    progress : callable, optional
        Called with the name of the table and the number of bytes downloaded.
    cancelled : callable, optional
        The download is stopped when this function returns ``True``.

    Returns
    -------
    errors : list of str
        Description of the downloads that failed (empty, if everything is updated).
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    errors = []
    for name, url, filename, read in [('NASA Exoplanet Archive', PLANETS_URL, PLANETS_FILE, _read_planets),
                                      ('JWST observations', JWST_URL, JWST_FILE, _read_jwst)]:
        try:
            _download(url, cache_dir / filename, read, lambda size, name=name: progress(name, size), cancelled)
        except DownloadCancelled:
            raise
        except requests.exceptions.Timeout:
            errors.append(name + ': the server did not respond')
        except requests.exceptions.ConnectionError:
            errors.append(name + ': could not connect to the server')
        except Exception as err:
            errors.append(name + ': ' + (str(err) or type(err).__name__))
    return errors


def _read_planets(path):
    """Read the table of planets; numbers calculated by the archive are listed in ``data.attrs['calculated']``."""
    data = pd.read_csv(path, compression='gzip', usecols=lambda c: _NOT_LOADED.search(c) is None, low_memory=False)
    if len(data) == 0 or not {'pl_name', 'hostname', 'pl_letter', 'ra', 'dec'} <= set(data.columns):
        raise ValueError('the downloaded file is not a table of planets')

    # The archive fills in several missing parameters (e.g., radii of the non-transiting planets from the mass-radius
    # relationship). We keep track of them, since they are not measurements.
    references = [c for c in data.columns if c.endswith('_reflink')]
    calculated = {}
    for c in references:
        mask = data[c].astype(str).str.contains('CALCULATED_VALUE', regex=False).to_numpy()
        if mask.any():
            calculated[c[:-len('_reflink')]] = mask
    data = data.drop(columns=references)
    data.attrs['calculated'] = calculated
    return data


def _read_jwst(path):
    """Read the table of JWST observations."""
    table = pd.read_csv(path, compression='gzip', encoding='utf-8', encoding_errors='replace')
    needed = {'hostname_nn', 'letter_nn', 'EquatorialCoordinates', 'Status', 'Event', 'ObservingMode', 'ProposalID'}
    if len(table) == 0 or not needed <= set(table.columns):
        raise ValueError('the downloaded file is not a table of JWST observations')
    return table


def load_population(cache_dir):
    """Read the cached tables, and add the columns ``jwst_status``, ``jwst_nobs``, and ``jwst_modes``.

    Returns
    -------
    data : pandas.DataFrame
        One row per planet. ``data.attrs`` contains ``'updated'`` (date of the
        download), ``'jwst'`` (whether the JWST table is available), and
        ``'jwst_unmatched'`` (JWST targets that can't be linked to one planet).
    """
    cache_dir = Path(cache_dir)
    path = cache_dir / PLANETS_FILE
    data = _read_planets(path)
    data.attrs['updated'] = datetime.fromtimestamp(path.stat().st_mtime)
    data.attrs['jwst'] = (cache_dir / JWST_FILE).exists()
    data.attrs['jwst_unmatched'] = []
    if data.attrs['jwst']:
        matched, unmatched = match_jwst(data, _read_jwst(cache_dir / JWST_FILE))
        attrs = data.attrs
        data = pd.concat([data, matched], axis=1)
        data.attrs = attrs
        data.attrs['jwst_unmatched'] = unmatched
    return data


# ----------------------------------------------------
# JWST targets
# ----------------------------------------------------
def _normalise(name):
    """Remove everything but letters and numbers (and signs, as in BD+05), e.g., ``HIP-41378 f`` to ``hip41378f``."""
    return re.sub(r'[^a-z0-9+]', '', str(name).lower())


def _parse_coordinates(text):
    """Convert ``hh mm ss.s +dd mm ss.s`` to degrees."""
    try:
        h, m, s, dd, dm, ds = str(text).split()
        sign = -1. if dd.startswith('-') else 1.
        return 15. * (int(h) + int(m) / 60 + float(s) / 3600), sign * (abs(int(dd)) + int(dm) / 60 + float(ds) / 3600)
    except ValueError:
        return np.nan, np.nan


def match_jwst(data, observations, radius=30.):
    """Find the planets that are in the table of JWST observations.

    Stars are identified with their coordinates, and planets with their names.
    If the names are different in the two tables (e.g., HD 222259 b is DS Tuc A b
    in the archive), the planet with the same letter around the closest star is used.

    Parameters
    ----------
    data : pandas.DataFrame
        Table of planets.
    observations : pandas.DataFrame
        Table of JWST observations.
    radius : float, optional
        Maximum separation, in arcsec. The coordinates are given at different
        epochs, so stars with a high proper motion are up to ~20 arcsec apart.

    Returns
    -------
    matched : pandas.DataFrame
        Columns ``jwst_status`` (``'Observed'``, ``'Planned'``, or missing),
        ``jwst_nobs`` (number of observations taken), and ``jwst_modes`` (modes
        with their program IDs, e.g., ``'Transit BOTS: 1366, 2512; Eclipse LRS: 1274'``),
        with the same index as ``data``.
    unmatched : list of str
        Targets with observations that can't be linked to one planet.
    """
    names = data['pl_name'].map(_normalise).to_numpy()
    hosts, letters = data['hostname'].to_numpy(), data['pl_letter'].to_numpy()
    ra, dec = data['ra'].to_numpy(float), data['dec'].to_numpy(float)

    def find(host, letter, event, coordinates):
        ra0, dec0 = _parse_coordinates(coordinates)
        dra = (ra - ra0 + 180.) % 360. - 180.
        separation = 3600. * np.hypot(dra * np.cos(np.radians(dec0)), dec - dec0)
        name = names == _normalise(host + letter)
        nearby = separation < radius
        if (name & nearby).any():
            return np.flatnonzero(name & nearby)[0]
        if nearby.any():
            system = hosts == hosts[np.nanargmin(separation)]
            planet = system & (letters == letter)
            if planet.any():
                return np.flatnonzero(planet)[0]
            # The planet is not specified ('X'): it is clear only when there is one planet in the system
            if letter == 'X' and event in ('Transit', 'Eclipse', 'PhaseC') and system.sum() == 1:
                return np.flatnonzero(system)[0]
            return None
        return np.flatnonzero(name)[0] if name.any() else None

    status = np.full(len(data), None, dtype=object)
    nobs = np.zeros(len(data), dtype=int)
    modes = [{} for _ in range(len(data))]    # Program IDs for each of the modes
    unmatched, found = set(), {}
    columns = ['hostname_nn', 'letter_nn', 'Event', 'EquatorialCoordinates', 'Status', 'ObservingMode', 'ProposalID']
    for host, letter, event, coordinates, state, mode, program in observations[columns].astype(str).itertuples(index=False):
        if state not in _JWST_OBSERVED | _JWST_PLANNED:
            continue
        # Several planets can be observed at once, e.g., 'b+c'
        for one in letter.split('+'):
            key = (host, one, event, coordinates)
            if key not in found:
                found[key] = find(*key)
            i = found[key]
            if i is None:
                unmatched.add(host + ' ' + one)
            elif state in _JWST_OBSERVED:
                status[i] = 'Observed'
                nobs[i] += 1
                programs = modes[i].setdefault(event + ' ' + mode, [])
                if program not in programs:
                    programs.append(program)
            elif status[i] is None:
                status[i] = 'Planned'

    modes = ['; '.join(mode + ': ' + ', '.join(programs) for mode, programs in m.items()) or None for m in modes]
    matched = pd.DataFrame({'jwst_status': status, 'jwst_nobs': nobs, 'jwst_modes': modes},
                           index=data.index)
    return matched, sorted(unmatched)


# ----------------------------------------------------
# Filters
# ----------------------------------------------------
def check_filter(column, operator, value):
    """Check a filter, and convert its operator to the one used in the viewer (e.g., ``'<='`` to ``'≤'``)."""
    operator = _ALIASES.get(operator, operator)
    if operator not in NUMERIC_OPERATORS and operator not in TEXT_OPERATORS:
        raise ValueError('Unknown operator ' + repr(operator) + ' in the filter on ' + repr(column) + '. Use one of: '
                         + ', '.join(list(NUMERIC_OPERATORS) + list(TEXT_OPERATORS)))
    if operator == 'between' and (isinstance(value, str) or np.size(value) != 2):
        raise ValueError("The filter 'between' on " + repr(column) + ' needs two values, e.g., (2, 4)')
    return column, operator, value


def filter_mask(data, filters):
    """Find the planets that satisfy all filters. Planets without a value of a filtered parameter are never selected.

    Parameters
    ----------
    data : pandas.DataFrame
        Table of planets.
    filters : list of tuple
        Filters as ``(column, operator, value)``, e.g., ``('pl_orbper', '<', 10)``
        or ``('pl_rade', 'between', (2, 4))``.

    Returns
    -------
    mask : ndarray of bool
    """
    mask = np.ones(len(data), dtype=bool)
    for column, operator, value in filters:
        column, operator, value = check_filter(column, operator, value)
        known = data[column].notna().to_numpy()
        if is_numeric(data, column):
            if operator not in NUMERIC_OPERATORS:
                raise ValueError(repr(operator) + ' can not be used with numbers (' + column + ')')
            with np.errstate(invalid='ignore'):
                value = [float(v) for v in value] if operator == 'between' else float(value)
                passed = NUMERIC_OPERATORS[operator](data[column].to_numpy(float), value)
        else:
            text, value = data[column].astype(str).str.lower(), str(value).strip().lower()
            if operator == 'contains':
                passed = text.str.contains(value, regex=False).to_numpy()
            elif operator in ('is', '='):
                passed = (text == value).to_numpy()
            elif operator in ('is not', '≠'):
                passed = (text != value).to_numpy()
            else:
                raise ValueError(repr(operator) + ' can not be used with text (' + column + ')')
        mask &= known & passed
    return mask


def save_table(cache_dir, data, mask, path):
    """Save the selected planets as a csv file, with all columns of the archive and the information on JWST.

    The values are copied as they are in the archive table (including references, and text versions of the parameters,
    which are not loaded in the viewer).
    """
    selected = data.loc[mask, ['pl_name'] + [c for c in data.columns if c.startswith('jwst_')]]
    table = pd.read_csv(Path(cache_dir) / PLANETS_FILE, compression='gzip', dtype=str, keep_default_na=False)
    table = table[table['pl_name'].isin(selected['pl_name'])].merge(selected, on='pl_name', how='left')
    if len(table) != len(selected):
        raise ValueError('the cached data was changed by another window: please open the viewer again')
    table.to_csv(path, index=False)


# ----------------------------------------------------
class ExoplanetViewer:
    """Interactive viewer for the population of all known exoplanets.

    Any two parameters from the composite table of the NASA Exoplanet Archive can be
    plotted against each other. Points can be color-coded with a third parameter,
    and scaled with a fourth one. The planets can be filtered on any number of
    parameters, and those observed with JWST can be marked with hexagons. Hovering
    over a point shows the properties of the planet; click on it to keep this information
    open, and to use the links to the NASA Exoplanet Archive and to the JWST programs.
    The table of the filtered planets can be saved as a csv file.

    Everything can be selected in the window; the parameters below only define what
    is shown first.

    Parameters
    ----------
    x, y : str, optional
        Columns of the archive to plot. Default is the planet radius (``'pl_rade'``)
        as a function of the orbital period (``'pl_orbper'``).
    color : str or None, optional
        Column used to color-code the points. Default is ``None``.
    size : str or None, optional
        Column used to scale the size of the points. Default is ``None``.
    filters : list of tuple, optional
        Filters as ``(column, operator, value)``. Operators are ``<``, ``<=``, ``>``,
        ``>=``, ``=``, ``!=``, and ``between`` (with two values, both included) for
        numbers, and ``is``, ``is not``, and ``contains`` for text. Planets need to satisfy all of the filters.
    jwst : bool, optional
        Whether to mark the planets observed with JWST. Default is ``False``.
    cmap : str, optional
        Matplotlib colormap name. Default is ``'viridis'``.
    cache_dir : str, optional
        Folder to cache the data. Default is ``~/.krithika/exoplanets``.

    Attributes
    ----------
    data : pandas.DataFrame or None
        Table of all planets (``None`` until the data is loaded by ``show``).

    Notes
    -----
    - The data is downloaded (~85 MB) when the viewer is used for the first time, and
      read from the cache after that. Use the "Update data" button to download it again.
    - Many values in the composite table are not measured, but calculated by the archive
      (e.g., with a mass-radius relationship). They are marked as "calculated" in the
      hover window.
    - Planets are marked as observed with JWST if at least one observation in the
      TrExoLiSTS table was executed. Planned observations are not marked.
    - This class needs ``pandas``, ``requests``, and one of ``PyQt5``, ``PyQt6``,
      ``PySide2``, or ``PySide6``.

    Examples
    --------
    >>> from krithika import ExoplanetViewer
    >>> viewer = ExoplanetViewer()                       # doctest: +SKIP
    >>> viewer.show()                                    # doctest: +SKIP

    Hot planets, color-coded by their temperature, with JWST targets marked:

    >>> viewer = ExoplanetViewer(x='pl_bmasse', y='pl_rade', color='pl_eqt',
    ...                          filters=[('pl_orbper', '<', 10)], jwst=True)  # doctest: +SKIP
    >>> viewer.show()                                    # doctest: +SKIP
    """

    def __init__(self, x='pl_orbper', y='pl_rade', color=None, size=None, filters=None, jwst=False, cmap='viridis',
                 cache_dir=None):
        self.x, self.y, self.color, self.size = x, y, color, size
        self.filters = [check_filter(*f) for f in (filters or [])]
        self.jwst = jwst
        self.cmap = cmap
        self.cache_dir = Path(cache_dir).expanduser() if cache_dir is not None else default_cache_dir()
        self.window = None

    @property
    def data(self):
        return None if self.window is None else self.window.data

    def show(self):
        """Display the interactive viewer window.

        The function returns when the window is closed, except in IPython or Jupyter
        with ``%gui qt`` (or ``%matplotlib qt``), where it returns immediately.
        """
        from ._exoplanetgui import open_window
        open_window(self)
