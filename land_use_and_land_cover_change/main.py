# cspell:ignore dotdict, mcgrath, pfts

import argparse
import os
import time
from pathlib import Path

import yaml
from config.validation import (
    validate_config,
    validate_main_files,
    validate_mcgrath_prepared_files,
    validate_pfts_file,
    validate_prepared_files,
)
from lut import LUT
from utils import dotdict, print_section_heading


def load_configuration(data: str) -> dotdict:
    """load configuration from yaml file"""

    # get path of folder containing the configuration files
    config_path = os.path.join(
        os.path.dirname(__file__), f"config/{data}"
    )

    # read configurations and store it in a dictionary
    with open(config_path) as stream:
        try:
            config: dict = yaml.safe_load(stream)
            # Expand environment variables in all path attributes
            for key, value in config.items():
                if isinstance(value, str) and (
                    ("dir" in key.lower()) or ("path" in key.lower()) or ("file" in key.lower())
                ):
                    config[key] = os.path.expandvars(value)

            return dotdict(config)
        except yaml.YAMLError as exc:
            raise ValueError(f"Invalid YAML configuration: {data}") from exc


def main(config_name: str | None = None, output_file: str | None = None):
    """
    Main function to run the LUT
    """

    print("Starting LUCAS LUT calculation...\n")
    print("LUCAS LUT version:", "v2.0.7")
    print("Start time:", time.strftime("%Y-%m-%d %H:%M:%S"))
    t_start = time.time()

    # Load configuration from /config/
    print("Loading configuration...")
    if config_name:
        config = load_configuration(config_name)
    else:
        # config: Any = load_configuration("LANDMATE_testdata-backward.yaml")
        # config: Any = load_configuration("LANDMATE_testdata-forward-rcp70.yaml")

        # LANDMATE, global, 10km, historical and future scenarios CMIP6: AIM-ssp370, IMAGE-ssp126, MAGPIE-ssp585, MESSAGE-ssp245.
        # config: Any = load_configuration("LANDMATE_PFT_v1.2_global_0.1deg_2015-hist.yaml")  # historical
        # config: Any = load_configuration("LANDMATE_PFT_v1.2_global_0.1deg_2015-rcp70.yaml")  # AIM-ssp370
        # config: Any = load_configuration("LANDMATE_PFT_v1.2_global_0.1deg_2015-rcp26.yaml")  # IMAGE-ssp126
        # config: Any = load_configuration("LANDMATE_PFT_v1.2_global_0.1deg_2015-rcp85.yaml")  # MAGPIE-ssp585
        # config: Any = load_configuration("LANDMATE_PFT_v1.2_global_0.1deg_2015-rcp45.yaml") # MESSAGE-ssp245

    print("Configuration loaded.\n")

    # Validate configuration
    print("Validating configuration...")
    validate_config(config)
    print("Configuration successfully validated.\n")

    # Initialize LUT class
    print("Initializing LUT...")
    lut = LUT(config)

    # Set output file in the LUT namelist if specified overriding the default output path
    if output_file is not None:
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        lut.namelist["F_LC_OUT"] = str(output_path)

    # Validate main files
    validate_main_files(lut.namelist, config)

    # Preparing the data for the lut calculation
    print_section_heading("Preparing PFTS data")
    lut.func_prepare_pfts_tmp_file()
    validate_pfts_file(lut.namelist, config)
    lut.func_prepare_pfts_file()
    if config.backgrd:
        print_section_heading("Preparing BACKGRD data")
        _t0 = time.time()
        lut.func_prepare_backgr_files()
        print(f"Preparing BACKGRD data - execution time: {time.time() - _t0:.2f}s")
    if config.prepare_mcgrath and not config.forward:
        print_section_heading("Preparing MCGRATH data")
        _t0 = time.time()
        lut.func_prepare_mcgrath()
        print(f"Preparing MCGRATH data - execution time: {time.time() - _t0:.2f}s")
    if config.mcgrath:
        validate_mcgrath_prepared_files(lut.namelist, config)
    if config.prepare_luh2_data:
        print_section_heading("Preparing LUH2 data")
        _t0 = time.time()
        lut.func_prepare_luh2_data()
        print(f"Preparing LUH2 data - execution time: {time.time() - _t0:.2f}s")

    # validating the prepared files
    validate_prepared_files(lut.namelist, config)

    # Running the LUT calculation
    print_section_heading("Calculating land use changes")
    if config.forward:
        print("FORWARD IN TIME")
        _t0 = time.time()
        lut.lucas_lut_forward()
        print(f"Applying LUT forward in time - execution time: {time.time() - _t0:.2f}s")
    else:
        print("BACKWARD IN TIME")
        _t0 = time.time()
        lut.lucas_lut_backward()
        print(f"Applying LUT backward in time - execution time: {time.time() - _t0:.2f}s")

    # Writing out the data
    print_section_heading("Writing out data")
    _t0 = time.time()
    lut.lucas_lut_output()
    print(f"Writing out data - execution time: {time.time() - _t0:.2f}s")
    print("LUCAS LUT SUCCESSFULLY FINISHED")
    print("End time:", time.strftime("%Y-%m-%d %H:%M:%S"))
    print(f"Total LUT execution time: {time.time() - t_start:.2f}s = ~{(time.time() - t_start)/60:.2f}min = ~{(time.time() - t_start)/3600:.2f}h")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the LUCAS land-use translator.")
    parser.add_argument(
        "--config",
        help="Configuration filename from the config directory",
    )
    parser.add_argument("--output-file", help="Override the generated NetCDF output path")
    args = parser.parse_args()
    main(config_name=args.config, output_file=args.output_file)
