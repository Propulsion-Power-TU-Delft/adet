"""Readers for the experimental data of the open test cases"""

from configparser import ConfigParser
from pathlib import Path

import numpy as np
from pandas import DataFrame, read_csv
from pint import Quantity

FILE = (
    Path(__file__).parents[3]
    / 'data/opencases/nasa_hecc/HECCtductData_TD00_12MilExitClearance.csv'
)
HECC_DESIGN_RPM = 21789
ECKARDT_DIR = Path(__file__).parents[3] / 'data/opencases/eckardt'


def hecc_speedline_data(perc_speed: float, rtol: float = 0.01) -> DataFrame:
    """Return the rows of the speedline at `perc_speed`.

    `perc_speed` is the fraction of the design corrected speed (1.0 = 100%).
    Points within `rtol` of the target speed belong to the speedline.
    """
    data = read_csv(FILE)

    mask = np.isclose(data['NCRPM'], perc_speed * HECC_DESIGN_RPM, rtol=rtol)
    if not mask.any():
        raise ValueError(f'No data for speedline at {perc_speed:.0%} of design speed')

    return data[mask].reset_index(drop=True)


HECC_VANELESS_FILE = FILE.parent / 'HECC_vaneless_BaselineMetalInlet.csv'


def hecc_vaneless_data() -> dict[int, DataFrame]:
    """Return the speedlines of the HECC with the vaneless diffuser, baseline
    metal inlet, as used in the TurboSim validation (TU Delft).

    One table per speed in rpm, sorted by mass flow: `MDOT` [kg/s], `PRTT`
    total-to-total pressure ratio and `ETA` efficiency at the vaneless diffuser
    outlet (R3 / R2 = 1.415). TurboSim compares `ETA` with its total-to-total
    efficiency, its digitisation script labels it as polytropic.
    """
    data = read_csv(HECC_VANELESS_FILE)
    return {
        int(rpm): group.sort_values('MDOT').reset_index(drop=True)
        for rpm, group in data.groupby('RPM')
    }


HECC_CFD_SPEEDS = (0.90, 0.95, 1.00)


def hecc_cfd_data(perc_speed: float) -> DataFrame:
    """Return the CFD speedline of the HECC with the vaneless diffuser at
    `perc_speed` (fraction of the design corrected speed), sorted by mass flow.

    Steady RANS single passage (ADS Code Leo) of Robles Vega et al. (2024),
    "NASA HECC Geometry and Performance Review Part 1". Inlet at 101325 Pa and
    288.15 K, so the mass flow `MDOT` [kg/s] is also the corrected one. The
    impeller quantities (`PR_IMP`, `TR_IMP`, `ETA_IMP`, total-to-total) are at
    the passage outflow, the impeller exit rating station (3 in the paper, 30
    in the test data, R = 9.108 in); the stage ones (`PR_STAGE`, `TR_STAGE`,
    `ETA_STAGE`) at the outlet of the exit duct.
    """
    path = (
        FILE.parent
        / f'HECC_vaneless_CFD_RoblesVega2024_{round(perc_speed * 100)}pct.csv'
    )
    if not path.exists():
        raise ValueError(
            f'No CFD data for speedline at {perc_speed:.0%} of design speed'
        )

    data = read_csv(path)
    data = data.rename(
        columns={
            'Mass Flow Avg': 'MDOT',
            'Impeller PRtt': 'PR_IMP',
            'Full stage PRtt': 'PR_STAGE',
            'Impeller TRtt': 'TR_IMP',
            'Full Stage TRtt': 'TR_STAGE',
            'Impeller ETAtt': 'ETA_IMP',
            'Full Stage ETAtt': 'ETA_STAGE',
        }
    )
    return data.sort_values('MDOT').reset_index(drop=True)


def eckardt_speedline_data(rotor: str, gamma: float = 1.4) -> dict[int, DataFrame]:
    """Return the measured speedlines of Eckardt impeller `rotor` ('O' or 'A').

    One table per speed in rpm, sorted by mass flow. Pressure ratio and
    efficiency were measured at different mass flows, so a row holds one of them.
    `ttr`, the total temperature rise ratio (Tt3 - Tt0) / Tt0 of a perfect gas,
    is given on the efficiency rows, with the pressure ratio interpolated there.
    """
    data = read_csv(ECKARDT_DIR / 'eckardt_speedlines.csv')
    data = data[data['rotor'] == rotor]
    if data.empty:
        raise ValueError(f'Unknown Eckardt impeller {rotor!r}')

    lines = {}
    for rpm, line in data.groupby('rpm'):
        line = line.sort_values('mdot_kg_s').reset_index(drop=True)
        pr = line.dropna(subset=['pr_tt'])
        pr_at_eta = np.interp(
            line['mdot_kg_s'], pr['mdot_kg_s'], pr['pr_tt'], left=np.nan, right=np.nan
        )
        line['ttr'] = (pr_at_eta ** ((gamma - 1) / gamma) - 1) / line['eta_tt']
        lines[int(rpm)] = line
    return lines


def eckardt_geometry(rotor: str) -> dict[str, Quantity]:
    """Return the geometry and design point of Eckardt impeller `rotor`.

    Taken from the TurboSim validation input, except the meridional and camber
    lengths and the inlet meridional angle, which it does not define.
    """
    if rotor not in ('O', 'A'):
        raise ValueError(f'Unknown Eckardt impeller {rotor!r}')

    config = ConfigParser()
    config.read(ECKARDT_DIR / f'config_Eckardt{rotor}.txt')
    geo = config['Geometry']
    oper = config['Operating_Conditions']
    # The station numbering of the two files differs
    inlet, exit_ = ('0', '1') if rotor == 'O' else ('1', '2')

    def value(section, key, unit='dimensionless'):
        return Quantity(float(section[key]), unit)

    paper = read_csv(ECKARDT_DIR / 'eckardt_paper_geometry.csv', index_col='parameter')

    return {
        'design_rpm': value(oper, 'rpm_design', 'rpm'),
        'design_mdot': value(oper, 'm_design', 'kg/s'),
        'r1_hub': value(geo, f'R{inlet}_hub', 'm'),
        'r1_tip': value(geo, f'R{inlet}_shroud', 'm'),
        'beta1_hub': -value(geo, f'beta{inlet}_hub_blade', 'deg'),
        'beta1_mid': -value(geo, f'beta{inlet}_mid_blade', 'deg'),
        'beta1_tip': -value(geo, f'beta{inlet}_shroud_blade', 'deg'),
        'r2': value(geo, f'R{exit_}', 'm'),
        'b2': value(geo, f'H{exit_}', 'm'),
        'backsweep': -value(geo, f'beta{exit_}_blade', 'deg'),
        'num_blades': value(geo, 'Nbl' if 'Nbl' in geo else 'Nbl_imp'),
        'axial_length': value(geo, 'Lax', 'm'),
        'tip_clearance_in': value(geo, 'tip_clearance_in', 'm'),
        'tip_clearance_out': value(geo, 'tip_clearance_out', 'm'),
        'back_clearance': value(geo, 'bf_clearance', 'm'),
        'roughness': value(geo, 'roughness', 'm'),
        't_le': value(geo, 't_le_min' if 't_le_min' in geo else 't_le_min_imp', 'm'),
        't_te': value(geo, 't_te_min' if 't_te_min' in geo else 't_te_min_imp', 'm'),
        'r3': value(geo, 'R_pinch', 'm'),
        'b3': value(geo, 'H_pinch', 'm'),
        'diff_friction': value(config['Advanced_Settings'], 'k_diff'),
        'chi1_mid': Quantity(float(paper.loc['chi1_mid', rotor]), 'deg'),
        'mer_length': Quantity(float(paper.loc['mer_length', rotor]), 'mm'),
        'camber_length': Quantity(float(paper.loc['camber_length', rotor]), 'mm'),
    }
