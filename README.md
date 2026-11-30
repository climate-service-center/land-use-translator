
# LUCAS Land Use Translator

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.15039127.svg)](https://doi.org/10.5281/zenodo.15039127)

This Python program generates high-resolution land use and land cover (LULC) datasets for regional climate modeling across both historical and future periods using land use change information from _Land-Use Harmonization_ data ([LUH2](https://luh.umd.edu/index.shtml)). The original project was developed in Fortran by Peter Hoffmann (see: [ESSD, 2023](https://essd.copernicus.org/articles/15/3819/2023/)) as part of HICSS project LANDMATE (https://hicss-hamburg.de/projects/landmate/index.php.en) and the CORDEX Flagship Pilot Study LUCAS (https://ms.hereon.de/cordex_fps_lucas/). By integrating this LULC data, climate models can more accurately simulate the impacts of land use changes on regional climate dynamics.

## Installation Guide

1. **After cloning the repository, change to the project directory**:

   ```bash
   cd project_name

2. **Install the required libraries** in a conda environment:

   ```bash
   conda env create -f lut-env.yml 

3. **Activate your environment**:

   ```bash
   conda activate lut

## Quick start (Example historical scenario 1950-2015 for Germany)

To get started with this project, follow these steps:

1. **Download required LUH2 data containing the land use change information to the projects data directory**:

   ```bash
   wget --continue --progress=bar --no-check-certificate \
    --directory-prefix land_use_and_land_cover_change/data/LUH_V2/luh2_v2h \
    "https://luh.umd.edu/LUH2/LUH2_v2h/transitions.nc" \
    "https://luh.umd.edu/LUH2/LUH2_v2h/states.nc" \
    "https://luh.umd.edu/LUH2/LUH2_v2h/management.nc" \
   ```

2. **Download global background files and exemplary PFT data file:**

   ```bash
   wget --continue --progress=bar --no-check-certificate \
    --directory-prefix land_use_and_land_cover_change/data \
    "https://zenodo.org/records/14981619/files/CROB_reg01_Global.nc" \
    "https://zenodo.org/records/14981619/files/FORB_reg01_Global.nc" \
    "https://zenodo.org/records/14981619/files/GRAB_reg01_Global.nc" \
    "https://zenodo.org/records/14981619/files/SHRB_reg01_Global.nc" \
    "https://zenodo.org/records/14981619/files/URBB_reg01_Global.nc" \
    "https://zenodo.org/records/14981619/files/PFTS_reg01.nc"
   ```

These files will be downloaded and saved in `data` directory.

3. **Run the program from the directory _land_use_and_land_cover_change_:**

```bash
cd land_use_and_land_cover_change
python main.py
```

4. **Output file:** The generated output file will be located in the  `land_use_and_land_cover_change/data/output/LUCAS_LUC/` directory. This output file contains the Plant Functional Type (PFT) fraction for the 14 PFTs and two non-vegetated land cover classes across the selected region, scenario, and timeline.

## Dataset Requirements

The following datasets are required to run the program:

- **Land Use (LU) Transitions provided by LUH2**: LU changes for the selected time period (will be filtered in case of providing larger datasets). The following files can be downloaded from the [LUH Data Portal](https://luh.umd.edu/data.shtml) for different scenarios (historical, historical_high, rcp19 etc.):
  - _transitions.nc_: The land-use transitions are the annual changes between land-use states.
  - _states.nc_: The land-use states are the fractions of each grid-cell occupied by various land-uses in a given year.
  - _management.nc_: Contains irrigation data; this file is only required if irrigation is enabled (i.e., if `irri` is set to True).
  - _add_tree_cover.nc_: Tree cover data; this file is only required if if addtree is enabled (i.e., if `addtree` is set to True).

These files should be then moved to `land_use_and_land_cover_change/data/`.

- **LANDMATE PFTs Maps**: Contains data for 14 Plant Functional Types (PFTs) and 2 non-vegetated land cover classes (urban and bare ground), providing detailed vegetation characterization. The data for Europe in 2015 can be downloaded from [WDC Climate](https://www.wdc-climate.de/ui/entry?acronym=LM_PFT_EUR_v1.1_afts). You can download the netcdf file for Europe (you will have to log in first). This file should be then moved to `land_use_and_land_cover_change/data/` and renamed as `PFTS_reg01.nc`.

- **McGrath Data (Optional)**: For the backward extension of historical forest type distribution, additional information on the relative distribution of broadleaf and needleleaf forests, derived from the McGrath dataset, can be utilized. For more information about obtaining this dataset, please contact the maintainers of this project.
- **Land-sea Mask (Optional)**:
  - By default, the land-sea mask will be calculated from the LANDMATE PFT maps based on land classification.
  - If you want to use a custom land-sea mask, you can provide the path to the file via the `path_file_lsm` parameter in the configuration file.
- **Background Data (Optional)**: In certain cases, where a certain vegetation type is not present within a grid cell but should be increased according to the LUH2 and the rules provided by the LUT, a background map of potential vegetation is needed.  
The project already provides global background data available [here](https://zenodo.org/records/14981619). The files are also downloaded under step 2 in [Quick start](#quick-start-example-historical-scenario-1950-2015-for-germany). This data can be used to enhance the simulation. To use background data, set `backgrd` to _True_ in the config file (please see [explanation below](#optional-file-paths)).  
If you prefer to use your own regional or global background data, you can specify the path to those data files via `path_file_back*` parameters in the config file (please see [explanation below](#optional-file-paths)).

By default, LUT expects data inputs in the `data/` directory in the repository. Custom paths to files can be specified via the corresponding setting in the config file (again please see below in the [configuration section](#optional-file-paths)).

## Configuration

The main configuration file is located at `config/main.yaml`. Modify the parameters in this file to customize the program:

### LUT configuration

- (`region`): Choose from pre-configured regions ("Germany", "Europe", "WestAfrica", "NorthAmerica", "Australasia"), or add a new region by providing the necessary grid files (located into `scripts/`) and coordinates (`coords`parameter).
- (`forward`): **True** for computation of future scenarios or **False** for historical reconstruction.
- (`backgrd`): True/False. Optionally include background data.
- (`mcgrath`): True/False for using mcgrath data in the LUT, only relevant for historical scenario.
- (`addtree`): True/False for using addtree data in the LUT, only relevant for future scenarios.
- (`irri`): True/False. Enable or disable irrigation data, if the irrigation dataset is available.
- (`syear`)/(`eyear`): Specify the time period for LU calculations by setting the starting year (`syear`) and ending year (`eyear`).
- (`mcgrath_eyear`): end year of mcgrath file (in case that its different from eyear).
- (`npfts`): number of npfts used in the LUT. Currently, 16 is required but might be changed if different land cover dataset is used.
- (`xsize`): xsize of the region.
- (`ysize`): ysize of the region.
- (`n_jobs`): number of parallel jobs (-1 means using all available cores, 1 means using a single core, and any positive integer specifies the number of cores to use)

### LUH2 prepare data configuration

- `prepare_luh2_data`: True/False. Files preparation for the LUT by extracting required data from the given transitions and landmate-pft-maps files.
- `prepare_mcgrath`: True/False. Preparation of Mcgrath data (Optional) for the LUT by extracting required data from given mcgrath file.
- `remap`: remapping method used for extracting data in the preparation data section (**bilinear** or **con2**).
- `scenario`: choose scenario to run LUT with ("historical", "historical_high", "historical_low", "rcp19", "rcp26", "rcp34", "rcp45", "rcp60", "rcp70", "rcp85").
- `grid`: choose the resolution in degrees.
- `coords`(Optional): add custom coordinates for the selected region.

### Optional file paths

- `path_file_trans`: optional custom file path to file containing transitions
- `path_file_states`: optional custom file path to file containing states
- `path_file_manag`: optional custom file path to file containing management information
- `path_file_addtree`: optional custom file path to file containing added tree cover information
- `path_file_lc_in`: optional custom file path to file containing starting PFT distribution
- `path_file_back*`: optional custom file path to background files for grass, shrubs, forest, cropland, urban
- `path_file_mcgrath`: optional custom file path to McGrath forest fraction file, only for historical scenario

### Land-seas Mask configuration

By default, the land-sea mask will be calculated from the LANDMATE PFT maps based on land classification. Using a custom land-sea mask can be done by specifying its file path and the corresponding variable name in the file:

- (`path_file_lsm`): Specify the path to the land-sea mask file if you prefer to use a custom one.
- (`rcm_lsm_var`): variable name in the RCM land-sea mask file in case of having specified another file in `path_file_lsm`.

### Additional configurations

- (`pfts_file_var`): name of the variable containing the PFT fractions in the file PFT file.
