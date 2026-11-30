import os

import xarray as xr
from cdo import Cdo
from cerberus import Validator
from lut_config import datadir, scenario_dict, scriptsdir, tf_file_syear, th_file_syear, zenodo_url

cdo = Cdo()

# define schema for configuration validation
schema = {
    "region": {
        "type": "string",
        "allowed": ["Australasia", "Europe", "Germany", "Global", "NorthAmerica", "WestAfrica"],
    },
    "forward": {"type": "boolean"},
    "addtree": {"type": "boolean"},
    "backgrd": {"type": "boolean"},
    "mcgrath": {"type": "boolean"},
    "irri": {"type": "boolean"},
    "prepare_luh2_data": {"type": "boolean"},
    "prepare_mcgrath": {"type": "boolean"},
    "syear": {"type": "integer"},
    "eyear": {"type": "integer"},
    "npfts": {"type": "integer"},
    "mcgrath_eyear": {"type": "integer", "nullable": True},
    "xsize": {"type": "integer"},
    "ysize": {"type": "integer"},
    "n_jobs": {"type": "integer"},
    "gradef": {"type": "integer"},
    "crodef": {"type": "integer"},
    "shrdef": {"type": "integer"},
    "remap": {"type": "string", "allowed": ["bilinear", "con2"]},
    "scenario": {
        "type": "string",
        "allowed": [
            "historical",
            "historical_high",
            "historical_low",
            "rcp19",
            "rcp26",
            "rcp34",
            "rcp45",
            "rcp60",
            "rcp70",
            "rcp85",
        ],
    },
    "grid": {"type": "float"},
    "rcm_lsm_var": {"type": "string"},
    "pfts_file_var": {"type": "string"},
    "path_file_states": {"type": "string", "nullable": True},
    "path_file_trans": {"type": "string", "nullable": True},
    "path_file_manag": {"type": "string", "nullable": True},
    "path_file_addtree": {"type": "string", "nullable": True},
    "path_file_lc_in": {"type": "string", "nullable": True},
    "path_file_backgra": {"type": "string", "nullable": True},
    "path_file_backshr": {"type": "string", "nullable": True},
    "path_file_backfor": {"type": "string", "nullable": True},
    "path_file_backurb": {"type": "string", "nullable": True},
    "path_file_backcro": {"type": "string", "nullable": True},
    "path_file_mcgrath": {"type": "string", "nullable": True},
    "path_file_lsm": {"type": "string", "nullable": True},
    "coords": {"type": "string", "nullable": True},
}


class CustomValidator(Validator):
    def _validate_allowed(self, allowed, field, value):
        """{'type': 'list'}"""
        if value not in allowed:
            self._error(field, f"unallowed value {value} --> Select one of the following values: {allowed}")


def validate_config(config) -> None:
    """
    validate given configuration.
    valid schema is given in the variable `schema`.
    """
    # initialize custom validator
    v = CustomValidator(schema)

    # run custom validator on config
    v.validate(config)

    # output validation results and check for other problems in config
    if v.errors:
        raise ValueError(v.errors)
    if config.syear >= config.eyear:
        raise ValueError("Starting year (syear) must be smaller than ending year (eyear)")
    if config.mcgrath_eyear and config.mcgrath:
        if config.mcgrath_eyear > config.eyear:
            raise ValueError("Mcgrath year (mcgrath_eyear) must be equal or smaller than ending year (eyear)")
        if config.mcgrath_eyear < config.syear:
            raise ValueError("Mcgrath year (mcgrath_eyear) must be equal or bigger than starting year (syear)")
    if config.coords:
        if len(config.coords.split(",")) != 4:
            raise ValueError("Coordinates must given as 4 values (lonmin,lonmax,latmin,latmax) separated by commas")
        try:
            [float(config.coords.split(",")[i]) for i in range(4)]
        except ValueError:
            raise ValueError("Coordinates must be given as float values")
    if not isinstance(config.n_jobs, int) or config.n_jobs < -1 or config.n_jobs == 0:
        raise ValueError(
            "Number of jobs (n_jobs) must be an integer greater than or equal to -1 and different from 0. The number -1 means using all available cores, 1 means using a single core, and any positive integer specifies the number of cores to use."
        )
    if isinstance(config.n_jobs, int) and config.n_jobs > os.cpu_count():
        config.n_jobs = os.cpu_count()
        raise Warning(
            f"Number of jobs (n_jobs) must be less than or equal to the number of available CPU cores ({os.cpu_count()}). Setting n_jobs to {config.n_jobs}."
        )


def validate_pfts_file(namelist, config):
    ds = xr.open_dataset(f"{namelist['F_LC_IN_REG'].replace('.nc', '_tmp.nc')}")
    x_dim = "x" if ds.sizes.get("x") else "lon" if ds.sizes.get("lon") else "rlon"
    y_dim = "y" if ds.sizes.get("y") else "lat" if ds.sizes.get("lat") else "rlat"
    try:
        year = config.syear if config.forward else config.eyear
        ds.sel(time=str(year))
    except KeyError:
        raise KeyError(
            f"Year {year} not found in file. Check if the file has the correct time dimensions or if syear/eyear are correctly set."
        )
    if config.xsize != ds.sizes.get(x_dim) or config.ysize != ds.sizes.get(y_dim):
        raise ValueError(
            f"Wrong sizes given. Expected {config.xsize}x{config.ysize} but got {ds.sizes.get(x_dim)}x{ds.sizes.get(y_dim)}. Check if the sizes coincide with the correspondig grid_reg file located in {scriptsdir}/."
        )


def validate_path(file, datadir=None, add_message=""):
    if datadir:
        if not os.path.isfile(os.path.join(datadir, file)):
            path = os.path.join(datadir, file)
            raise ValueError(f"File {path} does not exist. " + add_message)
    else:
        if not os.path.isfile(file):
            raise ValueError(f"File {file} does not exist. " + add_message)


def validate_main_files(namelist, config):
    # IT MIGHT BE SIMPLIFIED AND INCLUDED JUST IN THE INIT FUNCTION OF LUT
    back_prefixes = {
        "F_BACKGRA": ("path_file_backgra", "GRAB"),
        "F_BACKSHR": ("path_file_backshr", "SHRB"),
        "F_BACKFOR": ("path_file_backfor", "FORB"),
        "F_BACKCRO": ("path_file_backcro", "CROB"),
        "F_BACKURB": ("path_file_backurb", "URBB"),
    }
    for key, value in namelist.items():
        # checking if files exist
        if key == "F_GRID":
            validate_path(value)
        if key in ("F_LC_IN"):
            validate_path(value)
            validate_variable(value, config.pfts_file_var)
            validate_dimensions(value, config, type=2)
        if config.backgrd and key.startswith("F_BACK"):
            # this validation only takes place if in the yaml config file background is set to true.

            # F_BACK* files are prepared by func_prepare_backgr_files, which subsets/remaps a
            # user-provided source file to the region of interest and target resolution, or falls back
            # to the default global background file (always available at 0.1 deg resolution, i.e. "reg01")
            # if no (sufficient) user-provided file is given. Here we only check that a usable source is
            # available: either the user-provided file exists, or - if not provided - the default global
            # background file is present on disk. Always given that config.backgrd is True.

            # value in namelist always set, either to the file provided by the user or to the default path
            # but variable "provided_file" gets the path from the config where config_attr can be set to null (no user-provided background file)
            config_attr, prefix = back_prefixes[key]

            # if a user-provided background file exists, validate its path (if-case)
            if getattr(config, config_attr, None): 
                validate_path(value)
            else: # if no user-provided background file exists, validate the default global background file (else-case)
                validate_path(
                    value,
                    None,
                    add_message=(
                        f"Default global background file is missing. Please download the required "
                        f"background files from {zenodo_url} and place them in {datadir}."
                    ),
                )
        if config.path_file_lsm:
            validate_path(config.path_file_lsm)
            validate_dimensions(config.path_file_lsm, config)
            ds = xr.open_dataset(config.path_file_lsm, decode_times=False)
            try:
                ds[config.rcm_lsm_var]
            except KeyError:
                raise ValueError(f"Variable {config.rcm_lsm_var} not found in file {config.path_file_lsm}")
    if config.scenario in ["historical", "historical_high", "historical_low"]:
        sfile = "states.nc" if not config.path_file_states else config.path_file_states
        tfile = "transitions.nc" if not config.path_file_trans else config.path_file_trans
        mfile = "management.nc" if not config.path_file_manag else config.path_file_manag
    elif config.scenario in scenario_dict.keys():
        afile = (
            f"added_tree_cover_input4MIPs_landState_ScenarioMIP_UofMD-{scenario_dict[config.scenario]}-2-1-f_gn_2015-2100.nc"
            if not config.path_file_addtree
            else config.path_file_addtree
        )
        sfile = (
            f"multiple-states_input4MIPs_landState_ScenarioMIP_UofMD-{scenario_dict[config.scenario]}-2-1-f_gn_2015-2100.nc"
            if not config.path_file_states
            else config.path_file_states
        )
        tfile = (
            f"multiple-transitions_input4MIPs_landState_ScenarioMIP_UofMD-{scenario_dict[config.scenario]}-2-1-f_gn_2015-2100.nc"
            if not config.path_file_trans
            else config.path_file_trans
        )
        mfile = (
            f"multiple-management_input4MIPs_landState_ScenarioMIP_UofMD-{scenario_dict[config.scenario]}-2-1-f_gn_2015-2100.nc"
            if not config.path_file_manag
            else config.path_file_manag
        )
    if config.prepare_mcgrath:
        validate_path(
            namelist["F_MCGRATH"], datadir, add_message="Consider adding the missing file or unable option 'prepare_mcgrath'."
        )
    if config.prepare_luh2_data:
        validate_path(tfile, datadir)
        input_file = f"{datadir}/{tfile}" if not config.path_file_trans else config.path_file_trans
        validate_timerange(input_file, config)
        validate_path(sfile, datadir)
    if config.irri:
        if config.scenario not in ["historical", "historical_low", "historical_high"]:
            validate_path(sfile, datadir)
        validate_path(mfile, datadir)
    if config.addtree:
        validate_path(afile, datadir)


def validate_mcgrath_prepared_files(namelist, config):
    # Validate that the MCGRATH prepared file exists and has correct dimensions.
    validate_path(namelist["F_MCGRATH"], add_message="Consider enabling the option 'prepare_mcgrath' to prepare the missing file or unable 'mcgrath'.")
    validate_dimensions(namelist["F_MCGRATH"], config)


def validate_prepared_files(namelist, config):
    for key, value in namelist.items():
        # checking if files exist
        if key == "F_GRID":
            validate_path(value)
        elif (
            key not in ["F_IRRI_IN", "F_ADDTREE", "F_MCGRATH", "F_LC_OUT", "F_LC_IN"]
            and not key.startswith("F_BACK")
        ):
            validate_path(
                value, add_message="Consider enabling the option 'prepare_luh2_data' to prepare the missing file."
            )
        # checking file sizes

        if (
            key not in ["F_IRRI_IN", "F_ADDTREE", "F_MCGRATH", "F_GRID", "F_LC_OUT", "F_LC_IN"]
            and not key.startswith("F_BACK")
        ):
            validate_dimensions(value, config)

        if config.backgrd and key.startswith("F_BACK"):
            validate_path(value)
            validate_dimensions(value, config)

        if config.addtree and key == "F_ADDTREE":
            validate_path(value)
            validate_dimensions(value, config)

        if config.irri and key == "F_IRRI_IN":
            validate_path(
                value, add_message="Consider enabling the option 'prepare_luh2_data' to prepare the missing file."
            )
            validate_dimensions(value, config)


def validate_dimensions(value, config, type=1):
    ds = xr.open_dataset(value, decode_times=False)
    if not (ds.sizes.get("x") or ds.sizes.get("lon") or ds.sizes.get("rlon")) and not (
        ds.sizes.get("y") or ds.sizes.get("lat") or ds.sizes.get("rlat")
    ):
        raise ValueError(f"File {value} has wrong dimensions. Expected 2D but got {ds.sizes}")
    else:
        x_dim = "x" if ds.sizes.get("x") else "lon" if ds.sizes.get("lon") else "rlon"
        y_dim = "y" if ds.sizes.get("y") else "lat" if ds.sizes.get("lat") else "rlat"
    if type == 2:
        if ds.sizes.get(x_dim) < config.xsize or ds.sizes.get(y_dim) < config.ysize:
            raise ValueError(
                f"File {value} has wrong dimensions. Expected {config.xsize}x{config.ysize} but got {ds.sizes.get(x_dim)}x{ds.sizes.get(y_dim)}"
            )
    else:
        if ds.sizes.get(x_dim) != config.xsize or ds.sizes.get(y_dim) != config.ysize:
            raise ValueError(
                f"File {value} has wrong dimensions. Expected {config.xsize}x{config.ysize} but got {ds.sizes.get(x_dim)}x{ds.sizes.get(y_dim)}"
            )


def validate_variable(value, var):
    ds = xr.open_dataset(value, decode_times=False)
    if "var801" not in ds.variables and var not in ds.variables:
        raise ValueError(f"Neither Variable {var} or var8* found in file {value}")


def validate_timerange(input_file, config):
    init_year = tf_file_syear if config.forward else th_file_syear
    ds = xr.open_dataset(input_file, decode_times=False).sel(
        time=slice(config.syear - init_year, config.eyear - init_year)
    )
    if not ds.time.units.split()[2].split("-")[0] == str(init_year):
        raise ValueError(
            f"File {input_file} has wrong time dimensions. Did not find time range {config.syear}/{config.eyear}.Check if the transitions file belong to another scenario."
        )
