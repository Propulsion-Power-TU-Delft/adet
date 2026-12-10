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
