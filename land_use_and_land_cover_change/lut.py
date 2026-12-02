import os
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import xarray as xr
from cdo import Cdo
from joblib import Parallel, cpu_count, delayed


from lut_config import (
    CRO,
    CRODEF,
    CROPFTS,
    FOR,
    FORDEF,
    FORPFTS,
    GRADEF,
    GRAPFTS,
    ICR,
    IRR,
    NFV,
    PAS,
    PFT_ConEv,
    PFT_TeBrEv,
    PFT_TeBrDec,
    RAN,
    SHRDEF,
    SHRPFTS,
    URB,
    URBDEF,
    URBPFTS,
    coords,
    datadir,
    EvCon,
    get_output_file_title,
    lcd,
    luhdir,
    mcgdir,
    nr_crops,
    nr_forest,
    nr_grass,
    nr_shrubs,
    nr_urban,
    odir,
    oname,
    output_file_comment,
    pftdir,
    scenario_dict,
    scriptsdir,
    TeBrDec,
    TeBrEv,
    tf_file_syear,
    th_file_syear,
    vars_cro,
    vars_crops,
    vars_for,
    vars_gra,
    vars_irrig,
    vars_shr,
    vars_state,
    vars_urb,
    vers,
    zenodo_url,
)
from utils import get_git_info_str, print_section_heading

# Initialize CDO
cdo = Cdo()


class LUT:
    def __init__(self, config):
        """
        Initialization function for class LUT
        """
        # set all config parameters as class attributes
        for key, value in config.items():
            setattr(self, key, value)

        self.grid_number = str(self.grid).replace(".", "")  # remove dot from resolution in degree and store as string
        self.grid_res = float(self.grid_number) / 10 ** (len(self.grid_number) - 1)  # store the grid resolution as a float for later use
        self.grid = (
            f"reg{self.grid_number}_{self.region}"  # override variable 'grid' containing resolution to include region
        )
        self.lcd = lcd  # from lut_config.py, contains 'LSM' at the moment
        self.mcg = mcgdir  # from lut_config.py, containing McGrath file name
        self.glc = f"{lcd}-{config.eyear}-{vers}"  # global land cover file name, vers from lut_config.py specifying model version
        self.glc_lsm = f"{lcd}-2015-{vers}"
        self.namelist = self.generate_namelist()
        self.nr_crops = nr_crops
        self.nr_forest = nr_forest
        self.nr_grass = nr_grass
        self.nr_shrubs = nr_shrubs
        self.nr_urban = nr_urban
        self.years = abs(config.eyear - config.syear)
        self.rcm_lsm_var = config.rcm_lsm_var
        self.n_jobs = config.n_jobs if config.n_jobs else cpu_count()
        # if self.n_jobs == -1, set to number of available CPU cores, so no handling of negative values is needed in the rest of the code
        # the admissibility of the given number for n_jobs in the config file is already checked by the validator
        if self.n_jobs == -1:
            self.n_jobs = cpu_count()

        if self.coords:
            self.reg = self.coords
        else:
            # coords for predefined regions specified in lut_config.py
            if self.region == "Europe":
                self.reg = coords["Europe"]
            elif self.region == "Australasia":
                self.reg = coords["Australasia"]
            elif self.region == "NorthAmerica":
                self.reg = coords["NorthAmerica"]
            elif self.region == "Germany":
                self.reg = coords["Germany"]
            elif self.region == "Global":
                self.reg = coords["Global"]
            elif self.region == "WestAfrica":
                self.reg = coords["WestAfrica"]

        self.pfts_grass = GRAPFTS[0 : self.nr_grass]
        self.pfts_crops = CROPFTS[0 : self.nr_crops]
        self.pfts_shrubs = SHRPFTS[0 : self.nr_shrubs]
        self.pfts_forest = FORPFTS[0 : self.nr_forest]
        self.pfts_urban = URBPFTS[0 : self.nr_urban]
        self.pft_grass_default = GRADEF
        self.pft_crops_default = CRODEF
        self.pft_shrubs_default = SHRDEF
        self.pft_forest_default = FORDEF
        self.pft_urban_default = URBDEF
        self.pft_frac_ts = np.zeros((self.xsize, self.ysize, self.npfts, self.years + 1), dtype="float32")
        self.pfts_shrubs_grass = self.pfts_shrubs + self.pfts_grass

    def lucas_lut_forward(self):
        """
        This function runs the LUCAS LUT forward in time
        """
        _t0 = time.time()
        (
            rcm_lsm,
            pft_help,
            grass_backgr_help,
            crops_backgr_help,
            forest_backgr_help,
            shrubs_backgr_help,
            shrubs_grass_backgr,
            nfv2cro,
            cro2nfv,
            for2cro,
            cro2for,
            ran2cro,
            cro2ran,
            pas2cro,
            cro2pas,
            cro2urb,
            nfv2urb,
            for2urb,
            ran2urb,
            pas2urb,
            for2pas,
            pas2for,
            nfv2pas,
            ran2pas,
            pas2nfv,
            for2ran,
            ran2for,
            for2nfv,
            nfv2for,
            mcgrath_path,
            urb2cro,
            urb2nfv,
            urb2for,
            urb2ran,
            urb2pas,
            nfv2ran,
            nat2for,
            urban_backgr_help,
        ) = self.lucas_lut_input()
        print(f"LUCAS LUT input loaded in {time.time() - _t0:.2f}s.")

        # create list of arguments for lut transformation rules function for forward run
        transrules_args = [
            (
                "for2cro",
                for2cro,
                self.pfts_crops,
                self.pfts_forest,
                self.pfts_shrubs,
                self.pfts_grass,
                self.nr_crops,
                self.nr_forest,
                self.nr_shrubs,
                self.nr_grass,
                self.pft_crops_default,
                crops_backgr_help,
                False,
                3,
                False,
            ),
            (
                "nfv2cro",
                nfv2cro,
                self.pfts_crops,
                self.pfts_shrubs,
                self.pfts_grass,
                0,
                self.nr_crops,
                self.nr_shrubs,
                self.nr_grass,
                1,
                self.pft_crops_default,
                crops_backgr_help,
                False,
                2,
                False,
            ),
            (
                "ran2cro",
                ran2cro,
                self.pfts_crops,
                self.pfts_shrubs,
                self.pfts_grass,
                0,
                self.nr_crops,
                self.nr_shrubs,
                self.nr_grass,
                1,
                self.pft_crops_default,
                crops_backgr_help,
                False,
                2,
                False,
            ),
            (
                "pas2cro",
                pas2cro,
                self.pfts_crops,
                self.pfts_grass,
                0,
                0,
                self.nr_crops,
                self.nr_grass,
                1,
                1,
                self.pft_crops_default,
                crops_backgr_help,
                False,
                1,
                False,
            ),
            (
                "cro2for",
                cro2for,
                self.pfts_forest,
                self.pfts_crops,
                0,
                0,
                self.nr_forest,
                self.nr_crops,
                1,
                1,
                self.pft_forest_default,
                forest_backgr_help,
                self.backgrd,
                1,
                False,
            ),(
                "cro2nfv",
                cro2nfv,
                self.pfts_shrubs_grass,
                self.pfts_crops,
                0,
                0,
                self.nr_shrubs + self.nr_grass,
                self.nr_crops,
                1,
                1,
                self.pft_shrubs_default,
                shrubs_grass_backgr,
                self.backgrd,
                1,
                False,
            ),(
                "cro2ran",
                cro2ran,
                self.pfts_grass,
                self.pfts_crops,
                0,
                0,
                self.nr_grass,
                self.nr_crops,
                1,
                1,
                self.pft_grass_default,
                grass_backgr_help,
                self.backgrd,
                1,
                False,
            ),
            (
                "cro2pas",
                cro2pas,
                self.pfts_grass,
                self.pfts_crops,
                0,
                0,
                self.nr_grass,
                self.nr_crops,
                1,
                1,
                self.pft_grass_default,
                grass_backgr_help,
                self.backgrd,
                1,
                False,
            ),
            (
                "cro2urb",
                cro2urb,
                self.pfts_urban,
                self.pfts_crops,
                0,
                0,
                self.nr_urban,
                self.nr_crops,
                1,
                1,
                self.pft_urban_default,
                urban_backgr_help,
                False,
                1,
                False,
            ),
            (
                "for2urb",
                for2urb,
                self.pfts_urban,
                self.pfts_forest,
                self.pfts_shrubs,
                self.pfts_grass,
                self.nr_urban,
                self.nr_forest,
                self.nr_shrubs,
                self.nr_grass,
                self.pft_urban_default,
                urban_backgr_help,
                False,
                3,
                False,
            ),
            (
                "nfv2urb",
                nfv2urb,
                self.pfts_urban,
                self.pfts_shrubs,
                self.pfts_grass,
                0,
                self.nr_urban,
                self.nr_shrubs,
                self.nr_grass,
                1,
                self.pft_urban_default,
                urban_backgr_help,
                self.backgrd,
                2,
                False,
            ),
            (
                "ran2urb",
                ran2urb,
                self.pfts_urban,
                self.pfts_shrubs_grass,
                0,
                0,
                self.nr_urban,
                self.nr_shrubs + self.nr_grass,
                1,
                1,
                self.pft_urban_default,
                urban_backgr_help,
                False,
                1,
                False,
            ),
            (
                "pas2urb",
                pas2urb,
                self.pfts_urban,
                self.pfts_grass,
                0,
                0,
                self.nr_urban,
                self.nr_grass,
                1,
                1,
                self.pft_urban_default,
                urban_backgr_help,
                False,
                1,
                False,
            ),
            (
                "urb2cro",
                urb2cro,
                self.pfts_crops,
                self.pfts_urban,
                0,
                0,
                self.nr_crops,
                self.nr_urban,
                1,
                1,
                self.pft_crops_default,
                crops_backgr_help,
                False,
                1,
                False,
            ),
            (
                "urb2nfv",
                urb2nfv,
                self.pfts_shrubs_grass,
                self.pfts_urban,
                0,
                0,
                self.nr_shrubs + self.nr_grass,
                self.nr_urban,
                1,
                1,
                self.pft_shrubs_default,
                shrubs_grass_backgr,
                self.backgrd,
                1,
                False,
            ),
            (
                "urb2for",
                urb2for,
                self.pfts_forest,
                self.pfts_urban,
                0,
                0,
                self.nr_forest,
                self.nr_urban,
                1,
                1,
                self.pft_forest_default,
                forest_backgr_help,
                self.backgrd,
                1,
                False,
            ),
            (
                "urb2ran",
                urb2ran,
                self.pfts_shrubs_grass,
                self.pfts_urban,
                0,
                0,
                self.nr_shrubs + self.nr_grass,
                self.nr_urban,
                1,
                1,
                self.pft_shrubs_default,
                shrubs_grass_backgr,
                self.backgrd,
                1,
                False,
            ),
            (
                "urb2pas",
                urb2pas,
                self.pfts_grass,
                self.pfts_urban,
                0,
                0,
                self.nr_grass,
                self.nr_urban,
                1,
                1,
                self.pft_grass_default,
                grass_backgr_help,
                self.backgrd,
                1,
                False,
            ),
            (
                "for2pas",
                for2pas,
                self.pfts_grass,
                self.pfts_forest,
                0,
                0,
                self.nr_grass,
                self.nr_forest,
                1,
                1,
                self.pft_grass_default,
                grass_backgr_help,
                self.backgrd,
                1,
                False,
            ),
            (
                "nfv2pas",
                nfv2pas,
                self.pfts_grass,
                self.pfts_shrubs,
                0,
                0,
                self.nr_grass,
                self.nr_shrubs,
                1,
                1,
                self.pft_grass_default,
                grass_backgr_help,
                self.backgrd,
                1,
                False,
            ),
            (
                "ran2pas",
                ran2pas,
                self.pfts_grass,
                self.pfts_shrubs,
                0,
                0,
                self.nr_grass,
                self.nr_shrubs,
                1,
                1,
                self.pft_grass_default,
                grass_backgr_help,
                self.backgrd,
                1,
                False,
            ),
            (
                "pas2for",
                pas2for,
                self.pfts_forest,
                self.pfts_grass,
                0,
                0,
                self.nr_forest,
                self.nr_grass,
                1,
                1,
                self.pft_forest_default,
                forest_backgr_help,
                self.backgrd,
                1,
                False,
            ),
            (
                "pas2nfv",
                pas2nfv,
                self.pfts_shrubs,
                self.pfts_grass,
                0,
                0,
                self.nr_shrubs,
                self.nr_grass,
                1,
                1,
                self.pft_shrubs_default,
                shrubs_backgr_help,
                self.backgrd,
                1,
                False,
            ),
            (
                "for2ran",
                for2ran,
                self.pfts_shrubs_grass,
                self.pfts_forest,
                0,
                0,
                self.nr_shrubs + self.nr_grass,
                self.nr_forest,
                1,
                1,
                self.pft_shrubs_default,
                shrubs_grass_backgr,
                self.backgrd,
                1,
                False,
            ),
            (
                "ran2for",
                ran2for,
                self.pfts_forest,
                self.pfts_shrubs,
                self.pfts_grass,
                0,
                self.nr_forest,
                self.nr_shrubs,
                self.nr_grass,
                1,
                self.pft_forest_default,
                forest_backgr_help,
                self.backgrd,
                2,
                False,
            ),
        ]

        # iterate backward through years and apply LUT transformation rules
        print(f"Using {self.n_jobs} parallel jobs for transition rules.")
        for z in range(self.years):
            print("year", z)
            # iterate over different configuration of transition rules, apply them sequentially to the PFT fractions and update the PFT fractions after every application of transition rules
            for args in transrules_args:
                print(f"Applying transition rule {args[0]}...")
                _t0 = time.time()
                pft_help = self.lucas_lut_transrules(
                    args[1][z, :, :].data.T,
                    rcm_lsm,
                    pft_help,  # updated by every application of transition rules. Order of application of transition rules matters, therefore parallelization over transrules not possible
                    args[2],
                    args[3],
                    args[4],
                    args[5],
                    args[6],
                    args[7],
                    args[8],
                    args[9],
                    args[10],
                    args[11],
                    args[12],
                    args[13],
                    args[14],
                    n_jobs=self.n_jobs,
                )
                print(f"Transition rule {args[0]} applied in {time.time() - _t0:.2f} seconds.")

            ##pft_help = self.lucas_lut_transrules(for2nfv[z, :, :].data.T, rcm_lsm, pft_help, self.pfts_shrubs_grass, self.pfts_forest, 0, 0, self.nr_shrubs + self.nr_grass, self.nr_forest, 1, 1, self.pft_shrubs_default, shrubs_grass_backgr, self.backgrd, 1, False)
            ##pft_help = self.lucas_lut_transrules(nfv2for[z, :, :].data.T, rcm_lsm, pft_help, self.pfts_forest, self.pfts_shrubs, self.pfts_grass, 0, self.nr_forest, self.nr_shrubs, self.nr_grass, 1, self.pft_forest_default, forest_backgr_help, self.backgrd, 2, False)
            if self.addtree:
                _t0 = time.time()
                pft_help = self.lucas_lut_transrules(
                    nat2for[z, :, :].data.T,
                    rcm_lsm,
                    pft_help,
                    self.pfts_forest,
                    self.pfts_shrubs,
                    self.pfts_grass,
                    0,
                    self.nr_forest,
                    self.nr_shrubs,
                    self.nr_grass,
                    1,
                    self.pft_forest_default,
                    forest_backgr_help,
                    self.backgrd,
                    2,
                    False,
                    n_jobs=self.n_jobs,
                )
                print(f"Transition rule nat2for (add tree cover) applied in {time.time() - _t0:.2f} seconds.")
            self.pft_frac_ts[:, :, :, z + 1] = pft_help[:, :, :]
        # NORMALIZE TO GET A SUM OF 1 AND SET SEA POINTS TO MISSING VALUE

        # free memory to reduce RAM usage
        del pft_help
        del grass_backgr_help
        del crops_backgr_help
        del forest_backgr_help
        del shrubs_backgr_help
        del shrubs_grass_backgr
        del urban_backgr_help


        # set the number of jobs to 1 for the recalculation to avoid a peak in the memory usage
        self.n_jobs = 1
        _t0 = time.time()
        # self.recalc_pft_frac_ts(rcm_lsm)
        self.recalc_pft_frac_ts_old(rcm_lsm)
        # self.recalc_pft_frac_ts_vec(rcm_lsm)
        print(f"PFT fractions normalized (after transrules) in {time.time() - _t0:.2f} seconds.")
        if self.irri:
            print_section_heading("IRRIGATION")
            _t0 = time.time()
            self.lucas_lut_irrigation(rcm_lsm)
            print(f"Processing irrigation in {time.time() - _t0:.2f} seconds.")

            _t0 = time.time()
            self.recalc_null_pft_frac_ts(rcm_lsm)
            # self.recalc_null_pft_frac_ts_vec(rcm_lsm)
            print(f"Recalculating null PFT fractions in {time.time() - _t0:.2f} seconds.")

            _t0 = time.time()
            self.recalc_pft_frac_ts(rcm_lsm)
            # self.recalc_pft_frac_ts_vec(rcm_lsm)
            print(f"PFT fractions normalized (after irrigation) in {time.time() - _t0:.2f} seconds.")
        if self.mcgrath:
            print_section_heading("MCGRATH")
            _t0 = time.time()
            self.lucas_lut_mcgrath(rcm_lsm, mcgrath_path)
            print(f"Processing mcgrath in {time.time() - _t0:.2f} seconds.")

            _t0 = time.time()
            self.recalc_null_pft_frac_ts(rcm_lsm)
            # self.recalc_null_pft_frac_ts_vec(rcm_lsm)
            print(f"Recalculating null PFT fractions in {time.time() - _t0:.2f} seconds.")

            _t0 = time.time()
            self.recalc_pft_frac_ts(rcm_lsm)
            # self.recalc_pft_frac_ts_vec(rcm_lsm)
            print(f"PFT fractions normalized (after mcgrath) in {time.time() - _t0:.2f} seconds.")

    def lucas_lut_backward(self):
        """
        This function runs the LUCAS LUT backward in time
        """
        _t0 = time.time()
        (
            rcm_lsm,
            pft_help,
            grass_backgr_help,
            crops_backgr_help,
            forest_backgr_help,
            shrubs_backgr_help,
            shrubs_grass_backgr,
            nfv2cro,
            cro2nfv,
            for2cro,
            cro2for,
            ran2cro,
            cro2ran,
            pas2cro,
            cro2pas,
            cro2urb,
            nfv2urb,
            for2urb,
            ran2urb,
            pas2urb,
            for2pas,
            pas2for,
            nfv2pas,
            ran2pas,
            pas2nfv,
            for2ran,
            ran2for,
            for2nfv,
            nfv2for,
            mcgrath_path,
        ) = self.lucas_lut_input()
        print(f"LUCAS LUT input loaded in {time.time() - _t0:.2f}s.")

        # create list of arguments for lut transformation rules function for backward run
        transrules_args = [
            (
                "nfv2cro",
                nfv2cro,
                self.pfts_shrubs,
                self.pfts_crops,
                0,
                0,
                self.nr_shrubs,
                self.nr_crops,
                1,
                1,
                self.pft_shrubs_default,
                shrubs_backgr_help,
                self.backgrd,
                1,
                False,
            ),
            (
                "cro2nfv",
                cro2nfv,
                self.pfts_crops,
                self.pfts_shrubs,
                self.pfts_grass,
                0,
                self.nr_crops,
                self.nr_shrubs,
                self.nr_grass,
                1,
                self.pft_crops_default,
                crops_backgr_help,
                self.backgrd,
                2,
                False,
            ),
            (
                "for2cro",
                for2cro,
                self.pfts_forest,
                self.pfts_crops,
                0,
                0,
                self.nr_forest,
                self.nr_crops,
                1,
                1,
                self.pft_forest_default,
                forest_backgr_help,
                self.backgrd,
                1,
                self.mcgrath,
            ),
            (
                "cro2for",
                cro2for,
                self.pfts_crops,
                self.pfts_forest,
                self.pfts_shrubs,
                0,
                self.nr_crops,
                self.nr_forest,
                self.nr_shrubs,
                1,
                self.pft_crops_default,
                crops_backgr_help,
                False,
                2,
                False,
            ),
            (
                "ran2cro",
                ran2cro,
                self.pfts_grass,
                self.pfts_crops,
                0,
                0,
                self.nr_grass,
                self.nr_crops,
                1,
                1,
                self.pft_grass_default,
                grass_backgr_help,
                self.backgrd,
                1,
                False,
            ),
            (
                "cro2ran",
                cro2ran,
                self.pfts_crops,
                self.pfts_grass,
                0,
                0,
                self.nr_crops,
                self.nr_grass,
                1,
                1,
                self.pft_crops_default,
                crops_backgr_help,
                False,
                1,
                False,
            ),
            (
                "pas2cro",
                pas2cro,
                self.pfts_grass,
                self.pfts_crops,
                0,
                0,
                self.nr_grass,
                self.nr_crops,
                1,
                1,
                self.pft_grass_default,
                grass_backgr_help,
                self.backgrd,
                1,
                False,
            ),
            (
                "cro2pas",
                cro2pas,
                self.pfts_crops,
                self.pfts_grass,
                0,
                0,
                self.nr_crops,
                self.nr_grass,
                1,
                1,
                self.pft_crops_default,
                crops_backgr_help,
                False,
                1,
                False,
            ),
            (
                "cro2urb",
                cro2urb,
                self.pfts_crops,
                self.pfts_urban,
                0,
                0,
                self.nr_crops,
                self.nr_urban,
                1,
                1,
                self.pft_crops_default,
                crops_backgr_help,
                False,
                1,
                False,
            ),
            (
                "nfv2urb",
                nfv2urb,
                self.pfts_shrubs,
                self.pfts_urban,
                0,
                0,
                self.nr_shrubs,
                self.nr_urban,
                1,
                1,
                self.pft_shrubs_default,
                shrubs_backgr_help,
                self.backgrd,
                1,
                False,
            ),
            (
                "for2urb",
                for2urb,
                self.pfts_forest,
                self.pfts_urban,
                0,
                0,
                self.nr_forest,
                self.nr_urban,
                1,
                1,
                self.pft_forest_default,
                forest_backgr_help,
                self.backgrd,
                1,
                self.mcgrath,
            ),
            (
                "ran2urb",
                ran2urb,
                self.pfts_shrubs_grass,
                self.pfts_urban,
                0,
                0,
                self.nr_shrubs + self.nr_grass,
                self.nr_urban,
                1,
                1,
                self.pft_shrubs_default,
                shrubs_grass_backgr,
                self.backgrd,
                1,
                False,
            ),
            (
                "pas2urb",
                pas2urb,
                self.pfts_grass,
                self.pfts_urban,
                0,
                0,
                self.nr_grass,
                self.nr_urban,
                1,
                1,
                self.pft_grass_default,
                grass_backgr_help,
                self.backgrd,
                1,
                False,
            ),
            (
                "for2pas",
                for2pas,
                self.pfts_forest,
                self.pfts_grass,
                0,
                0,
                self.nr_forest,
                self.nr_grass,
                1,
                1,
                self.pft_forest_default,
                forest_backgr_help,
                self.backgrd,
                1,
                self.mcgrath,
            ),
            (
                "pas2for",
                pas2for,
                self.pfts_grass,
                self.pfts_forest,
                0,
                0,
                self.nr_grass,
                self.nr_forest,
                1,
                1,
                self.pft_grass_default,
                grass_backgr_help,
                self.backgrd,
                1,
                False,
            ),
            (
                "nfv2pas",
                nfv2pas,
                self.pfts_shrubs,
                self.pfts_grass,
                0,
                0,
                self.nr_shrubs,
                self.nr_grass,
                1,
                1,
                self.pft_shrubs_default,
                shrubs_backgr_help,
                self.backgrd,
                1,
                False,
            ),
            (
                "ran2pas",
                ran2pas,
                self.pfts_shrubs,
                self.pfts_grass,
                0,
                0,
                self.nr_shrubs,
                self.nr_grass,
                1,
                1,
                self.pft_shrubs_default,
                shrubs_backgr_help,
                self.backgrd,
                1,
                False,
            ),
            (
                "pas2nfv",
                pas2nfv,
                self.pfts_grass,
                self.pfts_shrubs,
                0,
                0,
                self.nr_grass,
                self.nr_shrubs,
                1,
                1,
                self.pft_grass_default,
                grass_backgr_help,
                self.backgrd,
                1,
                False,
            ),
            (
                "for2ran",
                for2ran,
                self.pfts_forest,
                self.pfts_shrubs,
                self.pfts_grass,
                0,
                self.nr_forest,
                self.nr_shrubs,
                self.nr_grass,
                1,
                self.pft_forest_default,
                forest_backgr_help,
                self.backgrd,
                2,
                self.mcgrath,
            ),
            (
                "ran2for",
                ran2for,
                self.pfts_shrubs_grass,
                self.pfts_forest,
                0,
                0,
                self.nr_grass + self.nr_shrubs,
                self.nr_forest,
                1,
                1,
                self.pft_shrubs_default,
                shrubs_grass_backgr,
                self.backgrd,
                1,
                False,
            ),
            (
                "for2nfv",
                for2nfv,
                self.pfts_forest,
                self.pfts_shrubs,
                self.pfts_grass,
                0,
                self.nr_forest,
                self.nr_shrubs,
                self.nr_grass,
                1,
                self.pft_forest_default,
                forest_backgr_help,
                self.backgrd,
                2,
                self.mcgrath,
            ),
            (
                "nfv2for",
                nfv2for,
                self.pfts_shrubs_grass,
                self.pfts_forest,
                0,
                0,
                self.nr_grass + self.nr_shrubs,
                self.nr_forest,
                1,
                1,
                self.pft_shrubs_default,
                shrubs_grass_backgr,
                self.backgrd,
                1,
                False,
            ),
        ]

        # iterate backward through years and apply LUT transformation rules
        print(f"Using {self.n_jobs} parallel jobs for transition rules.")
        for z in range(self.years):
            zz = self.years - z - 1
            print("year", zz)
            var_mcgfrac = self._load_mcgrath_year(mcgrath_path, zz) if self.mcgrath else None
            # iterate over different configuration of transition rules, apply them sequentially to the PFT fractions and update the PFT fractions after every application of transition rules
            for args in transrules_args:
                print(f"Applying transition rule {args[0]}...")
                _t0 = time.time()
                pft_help = self.lucas_lut_transrules(
                    args[1][zz, :, :].data.T,
                    rcm_lsm,
                    pft_help,  # updated by every application of transition rules. Order of application of transition rules matters, therefore parallelization of loop over transrules not possible
                    args[2],
                    args[3],
                    args[4],
                    args[5],
                    args[6],
                    args[7],
                    args[8],
                    args[9],
                    args[10],
                    args[11],
                    args[12],
                    args[13],
                    args[14],
                    mcgfrac=var_mcgfrac
                    if args[0] in ["for2cro", "for2urb", "for2pas", "for2ran", "for2nfv"]
                    else np.zeros((3), dtype="float32"),
                    n_jobs=self.n_jobs,
                )
                print(f"Transition rule {args[0]} applied in {time.time() - _t0:.2f} seconds.")

            self.pft_frac_ts[:, :, :, zz] = pft_help[:, :, :]
            del var_mcgfrac
        # NORMALIZE TO GET A SUM OF 1 AND SET SEA POINTS TO MISSING VALUE
        _t0 = time.time()
        self.recalc_pft_frac_ts(rcm_lsm)
        # self.recalc_pft_frac_ts_old(rcm_lsm)
        # self.recalc_pft_frac_ts_vec(rcm_lsm)
        print(f"PFT fractions normalized (after transrules) in {time.time() - _t0:.2f} seconds.")
        if self.irri:
            print_section_heading("IRRIGATION")
            _t0 = time.time()
            self.lucas_lut_irrigation(rcm_lsm)
            print(f"Irrigation applied in {time.time() - _t0:.2f} seconds.")

            _t0 = time.time()
            self.recalc_null_pft_frac_ts(rcm_lsm)
            # self.recalc_null_pft_frac_ts_vec(rcm_lsm)
            print(f"Null PFT fractions recalculated (after irrigation) in {time.time() - _t0:.2f} seconds.")

            _t0 = time.time()
            self.recalc_pft_frac_ts(rcm_lsm)
            # self.recalc_pft_frac_ts_vec(rcm_lsm)
            print(f"PFT fractions normalized (after irrigation) in {time.time() - _t0:.2f} seconds.")
        if self.mcgrath:
            print_section_heading("MCGRATH")
            self.lucas_lut_mcgrath(rcm_lsm, mcgrath_path)

            _t0 = time.time()
            self.recalc_null_pft_frac_ts(rcm_lsm)
            # self.recalc_null_pft_frac_ts_vec(rcm_lsm)
            print(f"Null PFT fractions recalculated (after mcgrath) in {time.time() - _t0:.2f} seconds.")

            _t0 = time.time()
            self.recalc_pft_frac_ts(rcm_lsm)
            # self.recalc_pft_frac_ts_vec(rcm_lsm)
            print(f"PFT fractions normalized (after mcgrath) in {time.time() - _t0:.2f} seconds.")

    def lucas_lut_transrules(
        self,
        trans,
        rcm_lsm,
        inpfts,
        pfts_1,
        pfts_2,
        pfts_3,
        pfts_4,
        nr_pfts_1,
        nr_pfts_2,
        nr_pfts_3,
        nr_pfts_4,
        defaultpft,
        backgrdpfts,
        backgrd,
        rule,
        mcgrath,
        mcgfrac=np.zeros((3), dtype="float32"),
        n_jobs=-1,
        VERB=False,
    ):
        """
        This function applies the transition rules to the input PFTs
        """
        # SUM VARIABLES
        pft_1_sum = np.sum(inpfts[:, :, np.array(pfts_1) - 1], axis=-1)
        pft_2_sum = np.sum(inpfts[:, :, np.array(pfts_2) - 1], axis=-1)
        pft_3_sum = (
            np.sum(inpfts[:, :, np.array(pfts_3) - 1], axis=-1)
            if rule >= 2
            else np.zeros((inpfts.shape[0], inpfts.shape[1]), dtype="float32")
        )
        pft_4_sum = (
            np.sum(inpfts[:, :, np.array(pfts_4) - 1], axis=-1)
            if rule >= 3
            else np.zeros((inpfts.shape[0], inpfts.shape[1]), dtype="float32")
        )
        mcg_sum = np.sum(mcgfrac, axis=-1) if mcgrath else np.zeros((inpfts.shape[0], inpfts.shape[1]), dtype="float32")
        mask_mcg_sum = mcg_sum == 1

        # STATIC VALUES TO RESTORE LATER
        inpfts_static_values = np.where(rcm_lsm[..., np.newaxis] > 0.0, -998, inpfts)
        inpfts_trans_static_values = np.where(trans[..., np.newaxis] > 0.0, -999, inpfts)

        def apply_rules(
            rule,
            trans,
            pft_1_sum,
            pft_2_sum,
            pft_3_sum,
            pft_4_sum,
            inpfts,
            mcgrath,
            mcgfrac,
            mcg_sum,
            mask_mcg_sum,
            backgrd,
            backgrdpfts,
            defaultpft,
            pfts_1,
            pfts_2,
            pfts_3,
            pfts_4,
            nr_pfts_1,
            nr_pfts_2,
            nr_pfts_3,
            nr_pfts_4,
        ):
            # make a writable copy of inpfts to avoid "assignment destination is read-only" errors
            inpfts = inpfts.copy()

            # HELP VARIABLES
            helper = np.zeros((inpfts.shape[0], inpfts.shape[1]), dtype="float32")
            helper_2 = np.zeros((inpfts.shape[0], inpfts.shape[1]), dtype="float32")
            helper_3 = np.zeros((inpfts.shape[0], inpfts.shape[1]), dtype="float32")

            # create necessary variables already here
            mask_trans: np.ndarray = np.zeros((inpfts.shape[0], inpfts.shape[1]), dtype=bool)
            filtered_pft_1_sum: np.ndarray = np.zeros((inpfts.shape[0], inpfts.shape[1]), dtype="float32")
            filtered_pft_2_sum: np.ndarray = np.zeros((inpfts.shape[0], inpfts.shape[1]), dtype="float32")
            filtered_pft_3_sum: np.ndarray = np.zeros((inpfts.shape[0], inpfts.shape[1]), dtype="float32")
            filtered_pft_4_sum: np.ndarray = np.zeros((inpfts.shape[0], inpfts.shape[1]), dtype="float32")
            filtered_trans: np.ndarray = np.zeros((inpfts.shape[0], inpfts.shape[1]), dtype="float32")
            mask_helper: np.ndarray = np.zeros((inpfts.shape[0], inpfts.shape[1]), dtype=bool)
            mask_helper_2: np.ndarray = np.zeros((inpfts.shape[0], inpfts.shape[1]), dtype=bool)
            filtered_helper: np.ndarray = np.zeros((inpfts.shape[0], inpfts.shape[1]), dtype="float32")
            filtered_helper_2: np.ndarray = np.zeros((inpfts.shape[0], inpfts.shape[1]), dtype="float32")
            var1: np.ndarray = np.zeros((inpfts.shape[0], inpfts.shape[1]), dtype="float32")
            var2: np.ndarray = np.zeros((inpfts.shape[0], inpfts.shape[1]), dtype="float32")

            # RULE 1 : subtract one group and increase one group
            if rule == 1:
                # limit the transition so that TRANS+PFT1 is less equal 1 and TRANS-PFT2 is greater equal 0
                trans = np.minimum(
                    trans,
                    np.minimum(
                        trans - np.maximum(0.0, pft_1_sum + trans - 1), trans - np.maximum(0.0, trans - pft_2_sum)
                    ),
                )
                mask_trans = trans > 0.0
                # filtering pft_2_sum and trans values to avoid division by zero
                filtered_pft_2_sum = np.where((mask_trans) & (pft_2_sum > 0.0), pft_2_sum, 1.0)
                filtered_trans = np.where((mask_trans) & (pft_2_sum > 0.0), trans, 0.0)

                # subtracting from PFT group 2
                for ipft in range(nr_pfts_2):
                    inpfts[:, :, pfts_2[ipft] - 1] = np.where(
                        (mask_trans) & (pft_2_sum > 0.0),
                        inpfts[:, :, pfts_2[ipft] - 1]
                        - (inpfts[:, :, pfts_2[ipft] - 1] / filtered_pft_2_sum * filtered_trans),
                        inpfts[:, :, pfts_2[ipft] - 1],
                    )
                    # if more fraction is removed than available set fraction to zero
                    helper = np.where(
                        (inpfts[:, :, pfts_2[ipft] - 1] < 0.0) & (pft_2_sum > 0.0) & (mask_trans),
                        helper + inpfts[:, :, pfts_2[ipft] - 1],
                        helper,
                    )
                    inpfts[:, :, pfts_2[ipft] - 1] = np.where(
                        (inpfts[:, :, pfts_2[ipft] - 1] < 0.0) & (pft_2_sum > 0.0) & (mask_trans),
                        0.0,
                        inpfts[:, :, pfts_2[ipft] - 1],
                    )

                # adjust transition if needed (not enough of PFT group 2), helper is always <= 0
                trans = np.where((mask_trans), np.maximum(0.0, trans + helper), trans)

                # if McGrath forest data should be used
                if mcgrath:
                    for ipft in range(2, 5):
                        inpfts[:, :, pfts_1[ipft] - 1] = np.where(
                            (mcgrath) & (mask_trans) & (mask_mcg_sum),
                            inpfts[:, :, pfts_1[ipft] - 1] + (mcgfrac[:, :, ipft - 2] * trans),
                            inpfts[:, :, pfts_1[ipft] - 1],
                        )
                # just use the relative fractions
                filtered_pft_1_sum = np.where(
                    (mask_trans) & (pft_1_sum > 0.0) & ((~mcgrath) | (~mask_mcg_sum)), pft_1_sum, 1
                )
                filtered_trans = np.where((mask_trans) & (pft_1_sum > 0.0) & ((~mcgrath) | (~mask_mcg_sum)), trans, 0)
                for ipft in range(nr_pfts_1):
                    inpfts[:, :, pfts_1[ipft] - 1] = np.where(
                        (mask_trans) & (pft_1_sum > 0.0) & ((~mcgrath) | (~mask_mcg_sum)),
                        inpfts[:, :, pfts_1[ipft] - 1]
                        + (inpfts[:, :, pfts_1[ipft] - 1] / filtered_pft_1_sum * filtered_trans),
                        inpfts[:, :, pfts_1[ipft] - 1],
                    )

                # adjust transition if needed (not enough of PFT group 1)
                if backgrd:
                    for ipft in range(nr_pfts_1):
                        inpfts[:, :, pfts_1[ipft] - 1] = np.where(
                            (pft_1_sum <= 0.0) & (mask_trans) & ((~mcgrath) | (~mask_mcg_sum)),
                            inpfts[:, :, pfts_1[ipft] - 1] + (backgrdpfts[:, :, ipft] * trans),
                            inpfts[:, :, pfts_1[ipft] - 1],
                        )
                else:
                    inpfts[:, :, defaultpft - 1] = np.where(
                        (pft_1_sum <= 0.0) & (mask_trans) & ((~mcgrath) | (~mask_mcg_sum)),
                        trans,
                        inpfts[:, :, defaultpft - 1],
                    )

            # RULE 2
            elif rule == 2:
                # limit the transition so that TRANS+PFT1 is less equal 1 and TRANS-(PFT2+PFT3) is greater equal 0
                trans = np.minimum(
                    trans,
                    np.minimum(
                        trans - np.maximum(0.0, pft_1_sum + trans - 1),
                        trans - np.maximum(0.0, trans - (pft_2_sum + pft_3_sum)),
                    ),
                )
                mask_trans = trans > 0.0
                # filtering pft_2_sum and trans values to avoid division by zero
                filtered_pft_2_sum = np.where((mask_trans) & (pft_2_sum > 0.0), pft_2_sum, 1.0)
                filtered_trans = np.where((mask_trans) & (pft_2_sum > 0.0), trans, 0.0)

                # subtracting from PFT group 2
                for ipft in range(nr_pfts_2):
                    inpfts[:, :, pfts_2[ipft] - 1] = np.where(
                        (mask_trans) & (pft_2_sum > 0.0),
                        inpfts[:, :, pfts_2[ipft] - 1]
                        - (inpfts[:, :, pfts_2[ipft] - 1] / filtered_pft_2_sum * filtered_trans),
                        inpfts[:, :, pfts_2[ipft] - 1],
                    )

                    # if more fraction is removed than available set fraction to zero
                    helper = np.where(
                        (inpfts[:, :, pfts_2[ipft] - 1] < 0.0) & (pft_2_sum > 0.0) & (mask_trans),
                        helper - inpfts[:, :, pfts_2[ipft] - 1],
                        helper,
                    )
                    inpfts[:, :, pfts_2[ipft] - 1] = np.where(
                        (inpfts[:, :, pfts_2[ipft] - 1] < 0.0) & (pft_2_sum > 0.0) & (mask_trans),
                        0.0,
                        inpfts[:, :, pfts_2[ipft] - 1],
                    )

                helper = np.where((mask_trans) & (pft_2_sum <= 0.0), trans, helper)
                mask_helper = helper > 0.0

                # filtering pft_3_sum and helper values to avoid division by zero
                filtered_pft_3_sum = np.where((mask_trans) & (mask_helper) & (pft_3_sum > 0.0), pft_3_sum, 1.0)
                filtered_helper = np.where((mask_trans) & (mask_helper) & (pft_3_sum > 0.0), helper, 0.0)
                for ipft in range(nr_pfts_3):
                    inpfts[:, :, pfts_3[ipft] - 1] = np.where(
                        (mask_trans) & (mask_helper) & (pft_3_sum > 0.0),
                        inpfts[:, :, pfts_3[ipft] - 1]
                        - (inpfts[:, :, pfts_3[ipft] - 1] / filtered_pft_3_sum * filtered_helper),
                        inpfts[:, :, pfts_3[ipft] - 1],
                    )
                    helper_2 = np.where(
                        (inpfts[:, :, pfts_3[ipft] - 1] < 0.0) & (pft_3_sum > 0.0) & (mask_trans) & (mask_helper),
                        helper_2 + inpfts[:, :, pfts_3[ipft] - 1],
                        helper_2,
                    )
                    inpfts[:, :, pfts_3[ipft] - 1] = np.where(
                        (inpfts[:, :, pfts_3[ipft] - 1] < 0.0) & (pft_3_sum > 0.0) & (mask_trans) & (mask_helper),
                        0.0,
                        inpfts[:, :, pfts_3[ipft] - 1],
                    )

                trans = np.where(mask_trans, np.maximum(0.0, trans + helper_2), trans)
                # if McGrath forest data should be used
                mask_mcg_sum = mcg_sum == 1
                if mcgrath:
                    for ipft in range(2, 5):
                        inpfts[:, :, pfts_1[ipft] - 1] = np.where(
                            (mask_trans) & (mask_mcg_sum) & (mcgrath),
                            inpfts[:, :, pfts_1[ipft] - 1] + (mcgfrac[:, :, ipft - 2] * trans),
                            inpfts[:, :, pfts_1[ipft] - 1],
                        )
                # just use the relative fractions
                filtered_pft_1_sum = np.where(
                    (mask_trans) & (pft_1_sum > 0.0) & ((~mcgrath) | (~mask_mcg_sum)), pft_1_sum, 1
                )
                filtered_trans = np.where((mask_trans) & (pft_1_sum > 0.0) & ((~mcgrath) | (~mask_mcg_sum)), trans, 0)
                for ipft in range(nr_pfts_1):
                    inpfts[:, :, pfts_1[ipft] - 1] = np.where(
                        (mask_trans) & (pft_1_sum > 0.0) & ((~mcgrath) | (~mask_mcg_sum)),
                        inpfts[:, :, pfts_1[ipft] - 1]
                        + (inpfts[:, :, pfts_1[ipft] - 1] / filtered_pft_1_sum * filtered_trans),
                        inpfts[:, :, pfts_1[ipft] - 1],
                    )
                if backgrd:
                    for ipft in range(nr_pfts_1):
                        inpfts[:, :, pfts_1[ipft] - 1] = np.where(
                            (pft_1_sum <= 0.0) & (mask_trans) & ((~mcgrath) | (~mask_mcg_sum)),
                            inpfts[:, :, pfts_1[ipft] - 1] + (backgrdpfts[:, :, ipft] * trans),
                            inpfts[:, :, pfts_1[ipft] - 1],
                        )
                else:
                    inpfts[:, :, defaultpft - 1] = np.where(
                        (pft_1_sum <= 0.0) & (mask_trans) & ((~mcgrath) | (~mask_mcg_sum)),
                        trans,
                        inpfts[:, :, defaultpft - 1],
                    )
            # RULE 3
            elif rule == 3:
                # limit the transition so that TRANS+PFT1 is less equal 1 and TRANS-(PFT2+PFT3) is greater equal 0
                var1 = trans - np.maximum(0.0, pft_1_sum + trans - 1.0)
                var2 = trans - np.maximum(0.0, trans - (pft_2_sum + pft_3_sum + pft_4_sum))

                trans = np.where(var1 < var2, var1, var2)
                mask_trans = trans > 0.0

                # filtering to avoid division by zero
                filtered_pft_2_sum = np.where((mask_trans) & (pft_2_sum > 0.0), pft_2_sum, 1.0)
                filtered_trans = np.where((mask_trans) & (pft_2_sum > 0.0), trans, 0.0)

                # subtracting from PFT group 2
                for ipft in range(nr_pfts_2):
                    inpfts[:, :, pfts_2[ipft] - 1] -= (
                        inpfts[:, :, pfts_2[ipft] - 1] / filtered_pft_2_sum * filtered_trans
                    )
                    inpfts_pfts_2 = inpfts[:, :, pfts_2[ipft] - 1]

                    # if more fraction is removed than available set fraction to zero
                    helper = np.where(
                        (mask_trans) & (inpfts[:, :, pfts_2[ipft] - 1] < 0.0) & (pft_2_sum > 0.0),
                        helper - inpfts[:, :, pfts_2[ipft] - 1],
                        helper,
                    )
                    inpfts[:, :, pfts_2[ipft] - 1] = np.where(
                        (mask_trans) & (inpfts[:, :, pfts_2[ipft] - 1] < 0.0) & (pft_2_sum > 0.0),
                        0.0,
                        inpfts[:, :, pfts_2[ipft] - 1],
                    )

                helper = np.where((mask_trans) & (pft_2_sum <= 0.0), trans, helper)
                mask_helper = helper > 0.0

                # filtering to avoid division by zero
                filtered_pft_3_sum = np.where((mask_trans) & (mask_helper) & (pft_3_sum > 0.0), pft_3_sum, 1.0)
                filtered_helper = np.where((mask_trans) & (mask_helper) & (pft_3_sum > 0.0), helper, 0.0)

                # subtracting from PFT group 3
                for ipft in range(nr_pfts_3):
                    inpfts[:, :, pfts_3[ipft] - 1] -= (
                        inpfts[:, :, pfts_3[ipft] - 1] / filtered_pft_3_sum * filtered_helper
                    )

                    # if more fraction is removed than available set fraction to zero
                    helper_2 = np.where(
                        (mask_trans) & (mask_helper) & (pft_3_sum > 0.0) & (inpfts[:, :, pfts_3[ipft] - 1] < 0.0),
                        helper_2 - inpfts[:, :, pfts_3[ipft] - 1],
                        helper_2,
                    )
                    inpfts[:, :, pfts_3[ipft] - 1] = np.where(
                        (mask_trans) & (mask_helper) & (pft_3_sum > 0.0) & (inpfts[:, :, pfts_3[ipft] - 1] < 0.0),
                        0.0,
                        inpfts[:, :, pfts_3[ipft] - 1],
                    )

                helper_2 = np.where((mask_trans) & (mask_helper) & (pft_3_sum <= 0.0), helper, helper_2)
                mask_helper_2 = helper_2 > 0.0

                # subtracting from PFT group 3
                filtered_pft_4_sum = np.where((mask_trans) & (mask_helper_2) & (pft_4_sum > 0.0), pft_4_sum, 1.0)
                filtered_helper_2 = np.where((mask_trans) & (mask_helper_2) & (pft_4_sum > 0.0), helper_2, 0.0)

                # adding from PFT group 4
                for ipft in range(nr_pfts_4):
                    inpfts[:, :, pfts_4[ipft] - 1] -= (
                        inpfts[:, :, pfts_4[ipft] - 1] / filtered_pft_4_sum * filtered_helper_2
                    )

                    # if more fraction is removed than available set fraction to zero
                    helper_3 = np.where(
                        (mask_trans) & (mask_helper_2) & (pft_4_sum > 0.0) & (inpfts[:, :, pfts_4[ipft] - 1] < 0.0),
                        helper_3 + inpfts[:, :, pfts_4[ipft] - 1],
                        helper_3,
                    )
                    inpfts[:, :, pfts_4[ipft] - 1] = np.where(
                        (mask_trans) & (mask_helper_2) & (pft_4_sum > 0.0) & (inpfts[:, :, pfts_4[ipft] - 1] < 0.0),
                        0.0,
                        inpfts[:, :, pfts_4[ipft] - 1],
                    )

                trans = np.where((mask_trans) & (pft_4_sum <= 0.0), np.maximum(0.0, trans + helper_3), trans)

                # if McGrath forest data should be used
                mask_mcg_sum = mcg_sum == 1
                if mcgrath:
                    for ipft in range(2, 5):
                        inpfts[:, :, pfts_1[ipft] - 1] = np.where(
                            (mask_trans) & (mask_mcg_sum) & (mcgrath),
                            inpfts[:, :, pfts_1[ipft] - 1] + (mcgfrac[:, :, ipft - 2] * trans),
                            inpfts[:, :, pfts_1[ipft] - 1],
                        )

                filtered_pft_1_sum = np.where(
                    (mask_trans) & (pft_1_sum > 0.0) & ((~mcgrath) | (~mask_mcg_sum)), pft_1_sum, 1.0
                )
                filtered_trans = np.where((mask_trans) & (pft_1_sum > 0.0) & ((~mcgrath) | (~mask_mcg_sum)), trans, 0.0)

                for ipft in range(nr_pfts_1):
                    inpfts[:, :, pfts_1[ipft] - 1] += (
                        inpfts[:, :, pfts_1[ipft] - 1] / filtered_pft_1_sum * filtered_trans
                    )
                if backgrd:
                    for ipft in range(nr_pfts_1):
                        inpfts[:, :, pfts_1[ipft] - 1] = np.where(
                            (mask_trans) & (pft_1_sum > 0.0) & ((~mcgrath) | (~mask_mcg_sum)),
                            inpfts[:, :, pfts_1[ipft] - 1],
                            inpfts[:, :, pfts_1[ipft] - 1] + (backgrdpfts[:, :, ipft] * trans),
                        )
                else:
                    inpfts[:, :, defaultpft - 1] = np.where(
                        (mask_trans) & (pft_1_sum > 0.0) & ((~mcgrath) | (~mask_mcg_sum)),
                        inpfts[:, :, defaultpft - 1],
                        trans,
                    )
            return inpfts

        # determine row indices where to tile for parallelization
        # no need to handle the case of n_jobs == -1 because this case is caught already in the constructor of the LUT class and n_jobs is set to the number of available CPUs
        n_jobs = min(n_jobs, self.xsize)  # ensure we don't create more jobs than rows
        rows_per_job: int = self.xsize // n_jobs
        row_indices: list[tuple[int, int]] = [(i * rows_per_job, (i + 1) * rows_per_job) for i in range(n_jobs)]
        row_indices[-1] = (row_indices[-1][0], self.xsize)  # ensure the last job covers any remaining rows

        results = Parallel(n_jobs=n_jobs)(
            delayed(apply_rules)(
                rule,
                trans[s_row:e_row],
                pft_1_sum[s_row:e_row],
                pft_2_sum[s_row:e_row],
                pft_3_sum[s_row:e_row],
                pft_4_sum[s_row:e_row],
                inpfts[s_row:e_row],
                mcgrath,
                mcgfrac[s_row:e_row] if mcgrath else np.zeros((e_row - s_row, inpfts.shape[1], 3), dtype="float32"),
                mcg_sum[s_row:e_row],
                mask_mcg_sum[s_row:e_row],
                backgrd,
                backgrdpfts[s_row:e_row],
                defaultpft,
                pfts_1,
                pfts_2,
                pfts_3,
                pfts_4,
                nr_pfts_1,
                nr_pfts_2,
                nr_pfts_3,
                nr_pfts_4,
            )
            for s_row, e_row in row_indices
        )

        for i, (s_row, e_row) in enumerate(row_indices):
            inpfts[s_row:e_row] = results[i]

        # RESTORE STATIC VALUES
        inpfts = np.where(inpfts_trans_static_values == -999, inpfts, inpfts_trans_static_values)
        inpfts = np.where(inpfts_static_values == -998, inpfts, inpfts_static_values)

        return inpfts

    def lucas_lut_input(self):
        """
        This function reads the necessary input data to run the LUT
        """
        pft_help = np.zeros((self.xsize, self.ysize, self.npfts), dtype="float32")
        year = self.syear if self.forward else self.eyear
        with xr.open_dataset(self.namelist["F_LC_IN_REG"]) as pft_frac:
            for i in range(self.npfts):
                num = i + 1
                pft_help[:, :, i] = pft_frac[f"var{800 + num}"].data.T
                if self.forward:
                    self.pft_frac_ts[:, :, i, 0] = pft_frac[f"var{800 + num}"].data.T
                else:
                    self.pft_frac_ts[:, :, i, self.years] = pft_frac[f"var{800 + num}"].data.T
        if self.forward:
            urban_backgr_help = np.zeros((self.xsize, self.ysize, self.nr_urban), dtype="float32")
            if self.backgrd:
                with xr.open_dataset(self.namelist["F_BACKURB"]) as urban_backgr:
                    for i in range(self.nr_urban):
                        num = i + 15
                        urban_backgr_help[:, :, i] = urban_backgr[f"var{800 + num}"].data[0, :, :].T
        grass_backgr_help = np.zeros((self.xsize, self.ysize, self.nr_grass), dtype="float32")
        if self.backgrd:
            with xr.open_dataset(self.namelist["F_BACKGRA"]) as grass_backgr:
                for i in range(self.nr_grass):
                    num = i + 9
                    grass_backgr_help[:, :, i] = grass_backgr[f"var{800 + num}"].data[0, :, :].T

        crops_backgr_help = np.zeros((self.xsize, self.ysize, self.nr_crops), dtype="float32")
        if self.backgrd:
            with xr.open_dataset(self.namelist["F_BACKCRO"]) as crops_backgr:
                for i in range(self.nr_crops):
                    num = i + 13
                    crops_backgr_help[:, :, i] = crops_backgr[f"var{800 + num}"].data[0, :, :].T
        forest_backgr_help = np.zeros((self.xsize, self.ysize, self.nr_forest), dtype="float32")
        if self.backgrd:
            with xr.open_dataset(self.namelist["F_BACKFOR"]) as forest_backgr:
                for i in range(self.nr_forest):
                    num = i + 1
                    forest_backgr_help[:, :, i] = forest_backgr[f"var{800 + num}"].data[0, :, :].T

        shrubs_backgr_help = np.zeros((self.xsize, self.ysize, self.nr_shrubs), dtype="float32")
        if self.backgrd:
            with xr.open_dataset(self.namelist["F_BACKSHR"]) as shrubs_backgr:
                for i in range(self.nr_shrubs):
                    num = i + 7
                    shrubs_backgr_help[:, :, i] = shrubs_backgr[f"var{800 + num}"].data[0, :, :].T

        shrubs_grass_backgr = np.zeros((self.xsize, self.ysize, self.nr_shrubs + self.nr_grass), dtype="float32")
        shrubs_grass_backgr[:, :, : self.nr_shrubs] = shrubs_backgr_help / 2.0
        shrubs_grass_backgr[:, :, self.nr_shrubs : (self.nr_grass + self.nr_shrubs)] = grass_backgr_help / 2.0
        # Keep only the path; McGrath fractions are loaded one year at a time when the data is actually needed.
        mcgrath_path = self.namelist["F_MCGRATH"] if self.mcgrath else None
        # RCM LSM
        if not self.path_file_lsm:
            rcm_lsm = self.func_prepare_lsm()
        else:
            with xr.open_dataset(self.path_file_lsm) as lsm_ds:
                lsm_var = lsm_ds[self.rcm_lsm_var]
                rcm_lsm = lsm_var.values.T if "time" not in lsm_var.dims else lsm_var.values[0, :, :].T

        # Transformation datasets
        nfv2cro = xr.open_dataset(self.namelist["F_NFV2CRO"], decode_times=False)["nfv2cro"]
        cro2nfv = xr.open_dataset(self.namelist["F_CRO2NFV"], decode_times=False)["cro2nfv"]
        for2cro = xr.open_dataset(self.namelist["F_FOR2CRO"], decode_times=False)["for2cro"]
        cro2for = xr.open_dataset(self.namelist["F_CRO2FOR"], decode_times=False)["cro2for"]
        ran2cro = xr.open_dataset(self.namelist["F_RAN2CRO"], decode_times=False)["ran2cro"]
        cro2ran = xr.open_dataset(self.namelist["F_CRO2RAN"], decode_times=False)["cro2ran"]
        pas2cro = xr.open_dataset(self.namelist["F_PAS2CRO"], decode_times=False)["pas2cro"]
        cro2pas = xr.open_dataset(self.namelist["F_CRO2PAS"], decode_times=False)["cro2pas"]
        cro2urb = xr.open_dataset(self.namelist["F_CRO2URB"], decode_times=False)["cro2urb"]
        nfv2urb = xr.open_dataset(self.namelist["F_NFV2URB"], decode_times=False)["nfv2urb"]
        for2urb = xr.open_dataset(self.namelist["F_FOR2URB"], decode_times=False)["for2urb"]
        ran2urb = xr.open_dataset(self.namelist["F_RAN2URB"], decode_times=False)["ran2urb"]
        pas2urb = xr.open_dataset(self.namelist["F_PAS2URB"], decode_times=False)["pas2urb"]
        for2pas = xr.open_dataset(self.namelist["F_FOR2PAS"], decode_times=False)["for2pas"]
        pas2for = xr.open_dataset(self.namelist["F_PAS2FOR"], decode_times=False)["pas2for"]
        nfv2pas = xr.open_dataset(self.namelist["F_NFV2PAS"], decode_times=False)["nfv2pas"]
        ran2pas = xr.open_dataset(self.namelist["F_RAN2PAS"], decode_times=False)["ran2pas"]
        # CHECK variable name
        pas2nfv = xr.open_dataset(self.namelist["F_PAS2NFV"], decode_times=False)["pas2nfv"]
        for2ran = xr.open_dataset(self.namelist["F_FOR2RAN"], decode_times=False)["for2ran"]
        ran2for = xr.open_dataset(self.namelist["F_RAN2FOR"], decode_times=False)["ran2for"]
        for2nfv = xr.open_dataset(self.namelist["F_FOR2NFV"], decode_times=False)["for2nfv"]
        nfv2for = xr.open_dataset(self.namelist["F_NFV2FOR"], decode_times=False)["nfv2for"]
        if self.forward:
            urb2cro = xr.open_dataset(self.namelist["F_URB2CRO"], decode_times=False)["urb2cro"]
            urb2nfv = xr.open_dataset(self.namelist["F_URB2NFV"], decode_times=False)["urb2nfv"]
            urb2for = xr.open_dataset(self.namelist["F_URB2FOR"], decode_times=False)["urb2for"]
            urb2ran = xr.open_dataset(self.namelist["F_URB2RAN"], decode_times=False)["urb2ran"]
            urb2pas = xr.open_dataset(self.namelist["F_URB2PAS"], decode_times=False)["urb2pas"]
            nfv2ran = xr.open_dataset(self.namelist["F_NFV2RAN"], decode_times=False)["nfv2ran"]
            nat2for = xr.open_dataset(self.namelist["F_ADDTREE"], decode_times=False)["added_tree_cover"] if self.addtree else None
            return (
                rcm_lsm,
                pft_help,
                grass_backgr_help,
                crops_backgr_help,
                forest_backgr_help,
                shrubs_backgr_help,
                shrubs_grass_backgr,
                nfv2cro,
                cro2nfv,
                for2cro,
                cro2for,
                ran2cro,
                cro2ran,
                pas2cro,
                cro2pas,
                cro2urb,
                nfv2urb,
                for2urb,
                ran2urb,
                pas2urb,
                for2pas,
                pas2for,
                nfv2pas,
                ran2pas,
                pas2nfv,
                for2ran,
                ran2for,
                for2nfv,
                nfv2for,
                mcgrath_path,
                urb2cro,
                urb2nfv,
                urb2for,
                urb2ran,
                urb2pas,
                nfv2ran,
                nat2for,
                urban_backgr_help,
            )

        return (
            rcm_lsm,
            pft_help,
            grass_backgr_help,
            crops_backgr_help,
            forest_backgr_help,
            shrubs_backgr_help,
            shrubs_grass_backgr,
            nfv2cro,
            cro2nfv,
            for2cro,
            cro2for,
            ran2cro,
            cro2ran,
            pas2cro,
            cro2pas,
            cro2urb,
            nfv2urb,
            for2urb,
            ran2urb,
            pas2urb,
            for2pas,
            pas2for,
            nfv2pas,
            ran2pas,
            pas2nfv,
            for2ran,
            ran2for,
            for2nfv,
            nfv2for,
            mcgrath_path,
        )

    def lucas_lut_irrigation(self, rcm_lsm):
        """
        This function applies the irrigation fractions to the PFT fractions
        """

        # function only uses and operates on self.pft_frac_ts, rcm_lsm, and self.years

        with xr.open_dataset(self.namelist["F_IRRI_IN"], decode_times=False, cache=False) as ds:
            for z in range(self.years + 1):
                irri_frac = ds["irrig_frac"][z, :, :].data.T
                mask = (rcm_lsm > 0.0) & ((self.pft_frac_ts[:, :, 12, z] + self.pft_frac_ts[:, :, 13, z]) > 0.0)
                sum_crops = self.pft_frac_ts[:, :, 12, z] + self.pft_frac_ts[:, :, 13, z]
                mask_sum_crops = sum_crops > 0.0
                irri_mask = irri_frac > 0.0
                self.pft_frac_ts[mask & irri_mask & mask_sum_crops, 12, z] = (
                    1.0 - irri_frac[mask & irri_mask & mask_sum_crops]
                ) * sum_crops[mask & irri_mask & mask_sum_crops]
                self.pft_frac_ts[mask & irri_mask & mask_sum_crops, 13, z] = (
                    irri_frac[mask & irri_mask & mask_sum_crops] * sum_crops[mask & irri_mask & mask_sum_crops]
                )
                self.pft_frac_ts[mask & ~irri_mask & mask_sum_crops, 12, z] = sum_crops[mask & ~irri_mask & mask_sum_crops]
                del irri_frac

    def recalc_pft_frac_ts(self, rcm_lsm):
        """
        This function recalculates the PFT fractions to be between 0-1
        Each year is normalized directly in the existing history array.
        """
        print("normalize to get a sum of 1 and set sea points to missing value")
        print("normalize one year at a time")

        # function only uses and operates on self.pft_frac_ts, rcm_lsm, and self.years

        mask = rcm_lsm > 0.0
        for z in range(self.years + 1):
            yearly_pfts = self.pft_frac_ts[:, :, :, z]
            pft_sum = np.sum(yearly_pfts, axis=2)
            pft_sum_mask = pft_sum > 0.0
            yearly_pfts[mask & pft_sum_mask, :] /= pft_sum[mask & pft_sum_mask, np.newaxis]
            yearly_pfts[~mask, :] = -999.0
            del yearly_pfts


    def recalc_pft_frac_ts_vec(self, rcm_lsm):
        """
        This function recalculates the PFT fractions to be between 0-1
        """
        print("normalize to get a sum of 1 and set sea points to missing value")

        # function only uses and operates on self.pft_frac_ts and rcm_lsm

        pft_sum = np.sum(self.pft_frac_ts, axis=2)
        total_mask = (rcm_lsm > 0.0)[..., np.newaxis] & (pft_sum > 0.0)    # broadcasting mask of shape xsize x ysize to shape of pft_sum_mask: xsize x ysize x years
        self.pft_frac_ts.transpose((0, 1, 3, 2))[total_mask] /= pft_sum[total_mask, np.newaxis]
        self.pft_frac_ts.transpose((0, 1, 3, 2))[~total_mask] = -999.0

    def recalc_pft_frac_ts_old(self, rcm_lsm):
        mask = rcm_lsm > 0.0
        for z in range(self.years + 1):
            pft_sum = np.sum(self.pft_frac_ts[:, :, :, z], axis=2)
            pft_sum_mask = pft_sum > 0.0
            self.pft_frac_ts[mask & pft_sum_mask, :, z] /= pft_sum[mask & pft_sum_mask, np.newaxis]
            self.pft_frac_ts[~mask, :, z] = -999.0

    def recalc_null_pft_frac_ts(self, rcm_lsm):
        """
        This function recalculates the PFT fractions to remove negative values and set them to 0
        Each year is updated directly in the existing history array.
        """
        print("remove negative values (they still occur due to rounding issues)")
        print("remove negative values one year at a time")

        # function only uses and operates on self.pft_frac_ts and rcm_lsm

        mask = rcm_lsm > 0.0
        for z in range(self.years + 1):
            yearly_pfts = self.pft_frac_ts[:, :, :, z]
            mask_pft_frac_ts = yearly_pfts < 0.0
            yearly_pfts[mask_pft_frac_ts] = 0.0
            pft_sum = np.sum(yearly_pfts, axis=2)
            pft_sum_mask = pft_sum > 0.0
            yearly_pfts[mask & pft_sum_mask, :] /= pft_sum[mask & pft_sum_mask, np.newaxis]
            del yearly_pfts


    def recalc_null_pft_frac_ts_vec(self, rcm_lsm):
        """
        This function recalculates the PFT fractions to remove negative values and set them to 0
        """
        print("remove negative values (they still occur due to rounding issues)")

        # function only uses and operates on self.pft_frac_ts and rcm_lsm
        self.pft_frac_ts[self.pft_frac_ts < 0.0] = 0.0
        pft_sum = np.sum(self.pft_frac_ts, axis=2)
        total_mask = (rcm_lsm > 0.0)[..., np.newaxis] & (pft_sum > 0.0)
        self.pft_frac_ts.transpose((0, 1, 3, 2))[total_mask] /= pft_sum[total_mask, np.newaxis]


    def _load_mcgrath_year(self, mcgrath_path, year):
        """Load a single (x, y, forest type) slice without caching other years."""
        fractions = np.empty((self.xsize, self.ysize, 3), dtype="float32")
        with xr.open_dataset(mcgrath_path, decode_times=False, cache=False) as dataset:
            for k in range(3):
                # Slice the on-disk time axis before accessing the NumPy data.
                fractions[:, :, k] = dataset[f"var{803 + k}"][year, :, :].values.T
        return fractions

    def lucas_lut_mcgrath(self, rcm_lsm, mcgrath_path):
        """
        Apply McGrath fractions using only two adjacent years in memory.
        """
        if self.years == 0:
            return
        mask_rcm_lsm = rcm_lsm > 0.0
        mcgrath_next = self._load_mcgrath_year(mcgrath_path, self.years)
        for z in range(self.years):
            sum_forest = np.zeros((self.xsize, self.ysize), dtype="float32")
            sum_forest_p1 = np.zeros((self.xsize, self.ysize), dtype="float32")
            sum_mcg = np.zeros((self.xsize, self.ysize), dtype="float32")
            d_mcg_frac = np.zeros((self.xsize, self.ysize, 3), dtype="float32")
            d_frac = np.zeros((self.xsize, self.ysize, 3), dtype="float32")
            d_forest = np.zeros((self.xsize, self.ysize, 3), dtype="float32")
            abssum = np.zeros((self.xsize, self.ysize), dtype="float32")
            zz = self.years - 1 - z
            mcgrath_current = self._load_mcgrath_year(mcgrath_path, zz)
            # compute sum of the three forest types for t and t+1 as well as sum of the forest fractions given by mcgrath
            for k in range(2, 5):
                sum_forest = np.where(mask_rcm_lsm, sum_forest + self.pft_frac_ts[:, :, k, zz], sum_forest)
                sum_forest_p1 = np.where(mask_rcm_lsm, sum_forest_p1 + self.pft_frac_ts[:, :, k, zz + 1], sum_forest_p1)
                sum_mcg = np.where(mask_rcm_lsm, sum_mcg + mcgrath_current[:, :, k - 2], sum_mcg)

            mask_sum_forest_p1 = sum_forest_p1 > 0.0
            mask_sum_mcg = sum_mcg > 0.0
            mask_sum_forest = sum_forest > 0.0
            # eliminate missing values
            for k in range(2, 5):
                sum_mcg = np.where(
                    mask_rcm_lsm
                    & ((mcgrath_current[:, :, k - 2] < -998.0) | (mcgrath_next[:, :, k - 2] < -998.0)),
                    0.0,
                    sum_mcg,
                )

            # Handle problem condition
            # if sum_forest_p1 < 0.0 or sum_forest < 0.0:
            #    pass

            # compute adjustment to mcgrath forest fractions only if sum of forest PFTs and sum of mcgrath data is greater zero
            for k in range(3):
                # conpute difference in forest type fractions (=Delta_mcg) compute absolute sum of Delta_mcg
                d_mcg_frac[:, :, k] = np.where(
                    mask_rcm_lsm & mask_sum_forest_p1 & mask_sum_mcg & mask_sum_forest,
                    mcgrath_next[:, :, k] - mcgrath_current[:, :, k],
                    d_mcg_frac[:, :, k],
                )
                abssum = np.where(
                    mask_rcm_lsm & mask_sum_forest_p1 & mask_sum_mcg & mask_sum_forest,
                    abssum + np.absolute(d_mcg_frac[:, :, k]),
                    abssum,
                )

            for k in range(2, 5):
                # compute difference in forest PFTs from t to t+1 (delta_forest_frac_p1=forest_pft_frac/(sum_forest(t+1)*(sum_forest(t+1)-sum_forest(t)))
                filtered_sum_forest_p1 = np.where(mask_rcm_lsm & (sum_forest_p1 > 0.0), sum_forest_p1, 1.0)
                rest = sum_forest_p1 - sum_forest
                rest = np.where(mask_rcm_lsm & (sum_forest_p1 > 0.0), rest, 0.0)
                d_forest[:, :, k - 2] = np.where(
                    mask_rcm_lsm & mask_sum_forest_p1 & mask_sum_mcg & mask_sum_forest,
                    self.pft_frac_ts[:, :, k, zz + 1] / filtered_sum_forest_p1 * rest,
                    d_forest[:, :, k - 2],
                )
            # continue only if there is a change in mcgrath data (i.e. Delta_mcg neq 0)
            mask_abssum = abssum > 0.0

            # compute change in fraction due to mcgrath data for each pft Delta_forest_frac_mcg=sum_forest(t+1)*Delta_mcg
            for k in range(2, 5):
                d_frac[:, :, k - 2] = np.where(
                    mask_rcm_lsm & mask_abssum & mask_sum_forest_p1 & mask_sum_mcg & mask_sum_forest,
                    sum_forest_p1 * d_mcg_frac[:, :, k - 2],
                    d_frac[:, :, k - 2],
                )
            for k in range(2, 5):
                self.pft_frac_ts[:, :, k, zz] = np.where(
                    mask_rcm_lsm & mask_abssum & mask_sum_forest_p1 & mask_sum_mcg & mask_sum_forest,
                    self.pft_frac_ts[:, :, k, zz + 1] - d_frac[:, :, k - 2] - d_forest[:, :, k - 2],
                    self.pft_frac_ts[:, :, k, zz],
                )
            lhelp = np.ones((self.xsize, self.ysize, 3), dtype="float32")
            helper = np.zeros((self.xsize, self.ysize), dtype="float32")
            # check if negative fractions occured, if so distrute negative fractions to fraction
            for k in range(2, 5):
                helper = np.where(
                    mask_rcm_lsm
                    & mask_abssum
                    & mask_sum_forest_p1
                    & mask_sum_mcg
                    & mask_sum_forest
                    & (self.pft_frac_ts[:, :, k, zz] < 0.0),
                    helper + self.pft_frac_ts[:, :, k, zz],
                    helper,
                )
                lhelp[:, :, k - 2] = np.where(
                    mask_rcm_lsm
                    & mask_abssum
                    & mask_sum_forest_p1
                    & mask_sum_mcg
                    & mask_sum_forest
                    & (self.pft_frac_ts[:, :, k, zz] < 0.0),
                    0.0,
                    lhelp[:, :, k - 2],
                )
                self.pft_frac_ts[:, :, k, zz] = np.where(
                    mask_rcm_lsm
                    & mask_abssum
                    & mask_sum_forest_p1
                    & mask_sum_mcg
                    & mask_sum_forest
                    & (self.pft_frac_ts[:, :, k, zz] < 0.0),
                    0.0,
                    self.pft_frac_ts[:, :, k, zz],
                )
            sum_helper = np.zeros((self.xsize, self.ysize), dtype="float32")
            sum_lhelp = np.zeros((self.xsize, self.ysize), dtype="float32")
            for k in range(3):
                sum_lhelp = np.where(
                    mask_rcm_lsm & mask_abssum & mask_sum_forest_p1 & mask_sum_mcg & mask_sum_forest,
                    sum_lhelp + lhelp[:, :, k],
                    sum_lhelp,
                )

            # if at least one fraction is below zero
            mask_sum_lhelp = sum_lhelp < 3
            # sum of fractions that are larger than zero
            mask_lhelp_1 = lhelp == 1
            for k in range(2, 5):
                sum_helper = np.where(
                    mask_rcm_lsm
                    & mask_abssum
                    & mask_sum_forest_p1
                    & mask_sum_mcg
                    & mask_sum_forest
                    & mask_sum_lhelp
                    & mask_lhelp_1[:, :, k - 2],
                    sum_helper + self.pft_frac_ts[:, :, k, zz],
                    sum_helper,
                )
            # if there is are fractions which are larger than zero add helper to these fractions
            mask_sum_helper = sum_helper > 0.0
            for k in range(2, 5):
                filtered_sum_helper = np.where(
                    mask_rcm_lsm
                    & mask_abssum
                    & mask_sum_forest_p1
                    & mask_sum_mcg
                    & mask_sum_forest
                    & mask_sum_lhelp
                    & mask_sum_helper
                    & mask_lhelp_1[:, :, k - 2],
                    sum_helper,
                    1.0,
                )
                filtered_helper = np.where(
                    mask_rcm_lsm
                    & mask_abssum
                    & mask_sum_forest_p1
                    & mask_sum_mcg
                    & mask_sum_forest
                    & mask_sum_lhelp
                    & mask_sum_helper
                    & mask_lhelp_1[:, :, k - 2],
                    helper,
                    0.0,
                )
                self.pft_frac_ts[:, :, k, zz] = np.where(
                    mask_rcm_lsm
                    & mask_abssum
                    & mask_sum_forest_p1
                    & mask_sum_mcg
                    & mask_sum_forest
                    & mask_sum_lhelp
                    & mask_sum_helper
                    & mask_lhelp_1[:, :, k - 2],
                    self.pft_frac_ts[:, :, k, zz]
                    + (self.pft_frac_ts[:, :, k, zz] / filtered_sum_helper * filtered_helper),
                    self.pft_frac_ts[:, :, k, zz],
                )
                self.pft_frac_ts[:, :, k, zz] = np.where(
                    mask_rcm_lsm
                    & mask_abssum
                    & mask_sum_forest_p1
                    & mask_sum_mcg
                    & mask_sum_forest
                    & mask_sum_lhelp
                    & ~mask_sum_helper,
                    self.pft_frac_ts[:, :, k, zz] - ((1 / 3) * helper),
                    self.pft_frac_ts[:, :, k, zz],
                )
            # abssum <= 0.0
            for k in range(2, 5):
                self.pft_frac_ts[:, :, k, zz] = np.where(
                    mask_rcm_lsm & ~mask_abssum & mask_sum_forest_p1 & mask_sum_mcg & mask_sum_forest,
                    self.pft_frac_ts[:, :, k, zz + 1] - d_forest[:, :, k - 2],
                    self.pft_frac_ts[:, :, k, zz],
                )
            lhelp = np.ones((self.xsize, self.ysize, 3), dtype="float32")
            helper = np.zeros((self.xsize, self.ysize), dtype="float32")
            for k in range(2, 5):
                helper = np.where(
                    mask_rcm_lsm
                    & ~mask_abssum
                    & (self.pft_frac_ts[:, :, k, zz] < 0.0)
                    & mask_sum_forest_p1
                    & mask_sum_mcg
                    & mask_sum_forest,
                    helper + self.pft_frac_ts[:, :, k, zz],
                    helper,
                )
                lhelp[:, :, k - 2] = np.where(
                    mask_rcm_lsm
                    & ~mask_abssum
                    & (self.pft_frac_ts[:, :, k, zz] < 0.0)
                    & mask_sum_forest_p1
                    & mask_sum_mcg
                    & mask_sum_forest,
                    0.0,
                    lhelp[:, :, k - 2],
                )
                self.pft_frac_ts[:, :, k, zz] = np.where(
                    mask_rcm_lsm
                    & ~mask_abssum
                    & (self.pft_frac_ts[:, :, k, zz] < 0.0)
                    & mask_sum_forest_p1
                    & mask_sum_mcg
                    & mask_sum_forest,
                    0.0,
                    self.pft_frac_ts[:, :, k, zz],
                )
            sum_helper = np.zeros((self.xsize, self.ysize), dtype="float32")
            sum_lhelp = np.zeros((self.xsize, self.ysize), dtype="float32")
            for k in range(3):
                sum_lhelp = np.where(
                    mask_rcm_lsm & ~mask_abssum & mask_sum_forest_p1 & mask_sum_mcg & mask_sum_forest,
                    sum_lhelp + lhelp[:, :, k],
                    sum_lhelp,
                )
            mask_sum_lhelp = sum_lhelp < 3
            mask_lhelp_1 = lhelp == 1
            for k in range(2, 5):
                sum_helper = np.where(
                    mask_rcm_lsm
                    & ~mask_abssum
                    & mask_sum_lhelp
                    & mask_lhelp_1[:, :, k - 2]
                    & mask_sum_forest_p1
                    & mask_sum_mcg
                    & mask_sum_forest,
                    sum_helper + self.pft_frac_ts[:, :, k, zz],
                    sum_helper,
                )
            mask_sum_helper = sum_helper > 0.0
            for k in range(2, 5):
                filter_sum_helper = np.where(
                    mask_rcm_lsm
                    & ~mask_abssum
                    & mask_sum_lhelp
                    & mask_sum_helper
                    & mask_lhelp_1[:, :, k - 2]
                    & mask_sum_forest_p1
                    & mask_sum_mcg
                    & mask_sum_forest,
                    sum_helper,
                    1.0,
                )
                filtered_helper = np.where(
                    mask_rcm_lsm
                    & ~mask_abssum
                    & mask_sum_lhelp
                    & mask_sum_helper
                    & mask_lhelp_1[:, :, k - 2]
                    & mask_sum_forest_p1
                    & mask_sum_mcg
                    & mask_sum_forest,
                    helper,
                    0.0,
                )
                self.pft_frac_ts[:, :, k, zz] = np.where(
                    mask_rcm_lsm
                    & ~mask_abssum
                    & mask_sum_lhelp
                    & mask_sum_helper
                    & mask_lhelp_1[:, :, k - 2]
                    & mask_sum_forest_p1
                    & mask_sum_mcg
                    & mask_sum_forest,
                    self.pft_frac_ts[:, :, k, zz]
                    + (self.pft_frac_ts[:, :, k, zz] / filtered_sum_helper * filtered_helper),
                    self.pft_frac_ts[:, :, k, zz],
                )
                self.pft_frac_ts[:, :, k, zz] = np.where(
                    mask_rcm_lsm
                    & ~mask_abssum
                    & mask_sum_lhelp
                    & ~mask_sum_helper
                    & mask_sum_forest_p1
                    & mask_sum_mcg
                    & mask_sum_forest,
                    self.pft_frac_ts[:, :, k, zz] - ((1 / 3) * helper),
                    self.pft_frac_ts[:, :, k, zz],
                )

            # Release the older slice and reuse this year in the next iteration.
            mcgrath_next = mcgrath_current
            del mcgrath_current
        del mcgrath_next

    def lucas_lut_output(self):
        """
        Save the LUT output (pft_frac_ts) to a NetCDF file
        """
        coords = self.reg.split(",")
        lon = np.linspace(float(coords[0]), float(coords[1]), self.xsize)
        lat = np.linspace(float(coords[2]), float(coords[3]), self.ysize)
        time = np.linspace(self.syear, self.eyear, self.years + 1)
        all_pfts_dataset = xr.Dataset()

        # Get metadata comment from external module
        title = get_output_file_title(self.forward, self.syear, self.eyear)

        for i in range(self.npfts):
            data_array = xr.DataArray(
                self.pft_frac_ts[:, :, i, :].T, dims=("time", "y", "x"), coords={"time": time, "x": lon, "y": lat}
            )

            # Assign units to the coordinates
            data_array.coords["time"].attrs = {
                "units": "years",
                "description": f"Time range from {self.syear} to {self.eyear}",
            }
            data_array.coords["x"].attrs["units"] = "degrees"
            data_array.coords["y"].attrs["units"] = "degrees"
            # Add descriptions to 'x' and 'y' coordinates
            data_array.coords["x"].attrs["description"] = (
                f"Longitude ranging from {float(coords[0])} to {float(coords[1])} degrees"
            )
            data_array.coords["y"].attrs["description"] = (
                f"Latitude ranging from {float(coords[2])} to {float(coords[3])} degrees"
            )
            # Convert to Dataset and specify the variable name
            var_name = f"var80{i + 1}" if i < 9 else f"var8{i + 1}"
            pft_dataset = data_array.to_dataset(name=var_name)

            # Merge into the all_pfts_dataset
            all_pfts_dataset = xr.merge([all_pfts_dataset, pft_dataset])

        # Add full metadata as a global attribute
        all_pfts_dataset.attrs["title"] = title
        all_pfts_dataset.attrs["region"] = self.region
        all_pfts_dataset.attrs["version"] = vers
        all_pfts_dataset.attrs["description"] = output_file_comment
        all_pfts_dataset.attrs["git_info"] = get_git_info_str()

        # Save the DataArray to a NetCDF file
        all_pfts_dataset.to_netcdf(self.namelist["F_LC_OUT"])

        print(f"Output saved to {self.namelist['F_LC_OUT']}")

    def generate_namelist(self):
        """
        Generate the namelist for the LUCAS-LUT model, this is used in the validation part
        """
        if self.grid == 0.25:
            ext = "NINT"
        else:
            if self.remap == "bilinear":
                ext = "BIL"
            else:
                ext = ""

        if self.scenario == "historical":
            sdir = f"{luhdir}/historic/{self.region}/{self.grid}"
        elif self.scenario == "historical_high":
            sdir = f"{luhdir}/historic_high/{self.region}/{self.grid}"
        elif self.scenario == "historical_low":
            sdir = f"{luhdir}/historic_low/{self.region}/{self.grid}"
        else:
            sdir = f"{luhdir}/scenarios/{self.scenario}/{self.region}/{self.grid}"

        # set name of output file
        ofile = f"{oname}_{self.scenario}_{self.syear}_{self.eyear}_{self.grid}" # base name
        if self.backgrd:
            ofile = f"{ofile}_backgrd"
        if self.irri:
            ofile = f"{ofile}_irri"
        if self.mcgrath and self.scenario in ["historical", "historical_high", "historical_low"]: # McGrath is only available for historical scenarios
            ofile = f"{ofile}_mcg"
        if self.addtree and self.scenario not in ["historical", "historical_high", "historical_low"]: # added tree cover is only available for future scenarios
            ofile = f"{ofile}_addtr"

        # Creating directories if they do not exist
        Path(os.path.join(sdir)).mkdir(parents=True, exist_ok=True)
        Path(mcgdir).mkdir(parents=True, exist_ok=True)
        Path(pftdir).mkdir(parents=True, exist_ok=True)
        Path(odir).mkdir(parents=True, exist_ok=True)
        year = self.syear if self.forward else self.eyear
        namelist_dict = {
            # FILES
            "F_LC_IN": f"{datadir}/PFTS_reg{self.grid_number}.nc" # default PFTs file
            if not self.path_file_lc_in
            else self.path_file_lc_in,  # pftfile
            "F_LC_IN_REG": f"{datadir}/PFTS_{self.glc}_{self.grid}.nc",  # pftfile regional
            "F_BACKGRA": f"{datadir}/GRAB_reg01_Global.nc" # default grassland background file if not provided by the user
            if not self.path_file_backgra
            else self.path_file_backgra,  # grabfile specified by user in config yaml file
            "F_BACKSHR": f"{datadir}/SHRB_reg01_Global.nc" # default shrub background file if not provided by the user
            if not self.path_file_backshr
            else self.path_file_backshr,  # shrbfile specified by user in config yaml file
            "F_BACKFOR": f"{datadir}/FORB_reg01_Global.nc" # default forest background file if not provided by the user
            if not self.path_file_backfor
            else self.path_file_backfor,  # forbfile specified by user in config yaml file
            "F_BACKCRO": f"{datadir}/CROB_reg01_Global.nc" # default cropland background file if not provided by the user
            if not self.path_file_backcro
            else self.path_file_backcro,  # crobfile specified by user in config yaml file
            "F_BACKURB": f"{datadir}/URBB_reg01_Global.nc" # default urban background file if not provided by the user
            if not self.path_file_backurb
            else self.path_file_backurb,  # urbbfile specified by user in config yaml file
            "F_MCGRATH": f"{mcgdir}/combined_species_mtc_{self.syear}_{self.eyear}_ForestBckgrdMcGrath_{self.grid}.nc" # default McGrath forest fraction file if not provided by the user
            if not self.path_file_mcgrath
            else self.path_file_mcgrath,  # mcgfile specified by user in config yaml file
            "F_IRRI_IN": f"{sdir}/irrigation_{self.syear}_{self.eyear}_{self.grid}.nc",  # irrfile
            "F_LC_OUT": f"{odir}/{ofile}.nc",  # outfile
            "F_FOR2CRO": f"{sdir}/transitions_{self.syear}_{self.eyear}_{self.region}_for2cro_{ext}_{self.grid}.nc",  # for2cro
            "F_CRO2FOR": f"{sdir}/transitions_{self.syear}_{self.eyear}_{self.region}_cro2for_{ext}_{self.grid}.nc",  # cro2for
            "F_FOR2RAN": f"{sdir}/transitions_{self.syear}_{self.eyear}_{self.region}_for2ran_{ext}_{self.grid}.nc",  # for2ran
            "F_RAN2FOR": f"{sdir}/transitions_{self.syear}_{self.eyear}_{self.region}_ran2for_{ext}_{self.grid}.nc",  # ran2for
            "F_FOR2PAS": f"{sdir}/transitions_{self.syear}_{self.eyear}_{self.region}_for2pas_{ext}_{self.grid}.nc",  # for2pas
            "F_PAS2FOR": f"{sdir}/transitions_{self.syear}_{self.eyear}_{self.region}_pas2for_{ext}_{self.grid}.nc",  # pas2for
            "F_FOR2URB": f"{sdir}/transitions_{self.syear}_{self.eyear}_{self.region}_for2urb_{ext}_{self.grid}.nc",  # for2urb
            "F_NFV2CRO": f"{sdir}/transitions_{self.syear}_{self.eyear}_{self.region}_nfv2cro_{ext}_{self.grid}.nc",  # nfv2cro
            "F_CRO2NFV": f"{sdir}/transitions_{self.syear}_{self.eyear}_{self.region}_cro2nfv_{ext}_{self.grid}.nc",  # cro2nfv
            "F_NFV2RAN": f"{sdir}/transitions_{self.syear}_{self.eyear}_{self.region}_nfv2ran_{ext}_{self.grid}.nc",  # nfv2ran
            "F_RAN2NFV": f"{sdir}/transitions_{self.syear}_{self.eyear}_{self.region}_ran2nfv_{ext}_{self.grid}.nc",  # ran2nfv
            "F_NFV2URB": f"{sdir}/transitions_{self.syear}_{self.eyear}_{self.region}_nfv2urb_{ext}_{self.grid}.nc",  # nfv2urb
            "F_RAN2CRO": f"{sdir}/transitions_{self.syear}_{self.eyear}_{self.region}_ran2cro_{ext}_{self.grid}.nc",  # ran2cro
            "F_CRO2RAN": f"{sdir}/transitions_{self.syear}_{self.eyear}_{self.region}_cro2ran_{ext}_{self.grid}.nc",  # cro2ran
            "F_RAN2URB": f"{sdir}/transitions_{self.syear}_{self.eyear}_{self.region}_ran2urb_{ext}_{self.grid}.nc",  # ran2urb
            "F_PAS2CRO": f"{sdir}/transitions_{self.syear}_{self.eyear}_{self.region}_pas2cro_{ext}_{self.grid}.nc",  # pas2cro
            "F_CRO2PAS": f"{sdir}/transitions_{self.syear}_{self.eyear}_{self.region}_cro2pas_{ext}_{self.grid}.nc",  # cro2pas
            "F_PAS2URB": f"{sdir}/transitions_{self.syear}_{self.eyear}_{self.region}_pas2urb_{ext}_{self.grid}.nc",  # pas2urb
            "F_CRO2URB": f"{sdir}/transitions_{self.syear}_{self.eyear}_{self.region}_cro2urb_{ext}_{self.grid}.nc",  # cro2urb
            "F_NFV2PAS": f"{sdir}/transitions_{self.syear}_{self.eyear}_{self.region}_nfv2pas_{ext}_{self.grid}.nc",  # nfv2pas
            "F_PAS2NFV": f"{sdir}/transitions_{self.syear}_{self.eyear}_{self.region}_pas2nfv_{ext}_{self.grid}.nc",  # pas2nfv
            "F_RAN2PAS": f"{sdir}/transitions_{self.syear}_{self.eyear}_{self.region}_ran2pas_{ext}_{self.grid}.nc",  # ran2pas
            "F_FOR2NFV": f"{sdir}/transitions_{self.syear}_{self.eyear}_{self.region}_for2nfv_{ext}_{self.grid}.nc",  # for2nfv
            "F_NFV2FOR": f"{sdir}/transitions_{self.syear}_{self.eyear}_{self.region}_nfv2for_{ext}_{self.grid}.nc",  # nfv2for
            "F_URB2FOR": f"{sdir}/transitions_{self.syear}_{self.eyear}_{self.region}_urb2for_{ext}_{self.grid}.nc",  # urb2for
            "F_URB2NFV": f"{sdir}/transitions_{self.syear}_{self.eyear}_{self.region}_urb2nfv_{ext}_{self.grid}.nc",  # urb2nfv
            "F_URB2CRO": f"{sdir}/transitions_{self.syear}_{self.eyear}_{self.region}_urb2cro_{ext}_{self.grid}.nc",  # urb2cro
            "F_URB2PAS": f"{sdir}/transitions_{self.syear}_{self.eyear}_{self.region}_urb2pas_{ext}_{self.grid}.nc",  # urb2pas
            "F_URB2RAN": f"{sdir}/transitions_{self.syear}_{self.eyear}_{self.region}_urb2ran_{ext}_{self.grid}.nc",  # urb2ran
            "F_ADDTREE": f"{sdir}/addtree_{self.syear}_{self.eyear}_{self.grid}.nc",  # nat2for
            "F_GRID": f"{scriptsdir}/grid_{self.grid}",  # grid
        }
        return namelist_dict

    def _get_file_geo_info(self, file):
        """
        Returns lon/lat bounds and (approximate) grid resolution (in degrees) of a NetCDF file.
        """
        with xr.open_dataset(file, decode_times=False) as ds:
            lon_name = "lon" if "lon" in ds.coords else "x" if "x" in ds.coords else "rlon"
            lat_name = "lat" if "lat" in ds.coords else "y" if "y" in ds.coords else "rlat"
            lon_res = abs(float(ds[lon_name].values[1] - ds[lon_name].values[0])) if ds[lon_name].values.size > 1 else None
            lat_res = abs(float(ds[lat_name].values[1] - ds[lat_name].values[0])) if ds[lat_name].values.size > 1 else None
        return lon_res, lat_res

    def _get_setgrid_operator(self, file, cdo_ind):
        """
        Returns the cdo operator string "-setgrid,<gridfile> " needed to geo-reference `file`, or "" if
        `file` already has a geo-referenced grid.

        If the grid of `file` is generic (no coordinates), the grid description file in `scriptsdir`
        whose xsize and ysize match the data is chosen. If several match, the one whose name appears
        in the file name is preferred (e.g. "reg01_Global" in "GRAB_reg01_Global.nc").
        """
        # parse the description of the first grid in the file
        griddes = {}
        for line in cdo_ind.griddes(input=file, options="-s"):
            if line.startswith("# gridID") and griddes:
                break  # only the first grid is relevant, all variables of the background files share it
            if "=" in line:
                key, value = line.split("=", 1)
                griddes[key.strip()] = value.strip()

        if griddes.get("gridtype") != "generic":
            return ""  # file is already geo-referenced, no setgrid needed

        xsize, ysize = griddes.get("xsize"), griddes.get("ysize")
        candidates = []
        for grid_file in sorted(Path(scriptsdir).glob("grid_*")):
            grid_info = {}
            with open(grid_file) as f:
                for line in f:
                    if "=" in line:
                        key, value = line.split("=", 1)
                        grid_info[key.strip()] = value.strip()
            if grid_info.get("xsize") == xsize and grid_info.get("ysize") == ysize:
                candidates.append(grid_file)

        if len(candidates) > 1:
            # prefer grid files whose name (without the "grid_" prefix) is part of the data file name
            by_name = [g for g in candidates if g.name.removeprefix("grid_") in Path(file).name]
            candidates = by_name or candidates
        if len(candidates) != 1:
            found = ", ".join(g.name for g in candidates) if candidates else "none"
            raise ValueError(
                f"{file} has no geo-referencing (generic grid with {xsize}x{ysize} points) and no unique "
                f"matching grid description was found in {scriptsdir} (matches: {found}). Please add a "
                f"grid description file 'grid_<name>' for this file to {scriptsdir}."
            )
        return f"-setgrid,{candidates[0]} "

    def func_prepare_backgr_files(self):
        """
        Prepare background files needed for the LUT, i.e., if the parameter `backgrd` is set to True in the configuration.

        For every background category (grassland, shrub, forest, cropland, urban):
          1. If the user provided a background file (`path_file_back*`), it is used without further checks
             as the source, provided it exists. Otherwise a warning is printed and the function
             falls back to the default global background file (2.).
          2. The default global background file (`{PREFIX}B_reg01_Global.nc` in
             `datadir`, always at 0.1 deg resolution) is global by construction and
             therefore always covers the full region of interest. It only needs to
             be present on disk (downloaded from Zenodo). If it is missing, a
             FileNotFoundError is raised pointing to the Zenodo record.
          3. The chosen source file is subset to the region of interest via
             `cdo sellonlatbox` (this also discards any surplus area if the source
             covers more than the region of interest).
          4. In case of the default background files, it is checked if the resolution matches the target resolution
             (`self.resolution`). If no, the subset is remapped to the target grid via
             cdo (`remapbil`/`remapcon2`, depending on `self.remap`).
        """

        def _prepare_backgrd(self, namelist_key, prefix, varlist):
            """
            Auxiliary function to prepare background files in parallel
            """
            cdo_ind = Cdo()         # launch independent instance of Cdo to avoid conflicts with other Cdo instances running in parallel

            source_file = self.namelist[namelist_key]               # path to background file as given by self.namelist
            target_file = source_file.replace(".nc", "-roi.nc")     # path to cropped background file, to be used in the calculations

            # the published background files carry no coordinates (generic grid), so a matching grid description has to be attached.
            # files that are already geo-referenced are used as they are.
            setgrid_op = self._get_setgrid_operator(source_file, cdo_ind)

            # select the corresponding subset of the source file and check its resolution against the target grid resolution
            print(f"Select the region of interest from the {prefix} background file.")
            # unclear if step makes sense if the geo-information cannot retrieved.
            cdo_ind.sellonlatbox(
                self.reg, # self.reg stores the region extent given as lon and lat
                input=f"{setgrid_op}-selvar,{varlist} {source_file}",
                output=target_file,
            )
            

            ### TODO: preparation done to also deal with the case when a background file (either custom or default) needs to be remapped to the target grid resolution. Needs to be tested and verified. In the first tests, it produced "RuntimeWarning: overflow encountered in multiply"
            # try to retrieve the geo-referencing information from the target file to check if remapping is needed.
            # try:
            #     # get geo information from source file
            #     lon_res, lat_res = self._get_file_geo_info(target_file)
                    
            #     # check if the resolution of the source file matches the target grid resolution. if not, do a remapping to the target grid
            #     if not (np.isclose(self.grid_res, lon_res) and np.isclose(self.grid_res, lat_res)):
            #         print(f"Resolution of the source file ({lon_res}x{lat_res}) does not match the target grid resolution ({self.grid_res}x{self.grid_res}). Remapping is needed.")
            #         print(f"Use remapping method: {remap_com}")
            #         if remap_com == "remapbil":
            #             cdo_ind.remapbil(
            #                 f"{scriptsdir}/grid_{self.grid}",
            #                 input=target_file,
            #                 output=target_file,
            #             )
            #         elif remap_com == "remapcon2":
            #             cdo_ind.remapcon2(
            #                 f"{scriptsdir}/grid_{self.grid}",
            #                 input=target_file,
            #                 output=target_file,
            #             )
            # except ValueError:
            #     warnings.warn(f"Could not retrieve geo-information from {prefix} background file. Therefore, compare only the number of grid cells in x (lon) and y (lat) direction of the {prefix} background file with the region of interest. In case of a match, it is assumed that both files use the same grid.")

            #     # since it was not possible to retrieve geo-information from the background file, compare only the number of grid cells in x and y direction in the source file with the region of interest
            #     ds = xr.open_dataset(target_file, decode_times=False)
            #     if self.xsize != ds.dims["x"] or self.ysize != ds.dims["y"]:
            #         # in case the number of grid cells does not match, raise an error
            #         raise ValueError(f"The number of grid cells in the {prefix} background file does not match the region of interest, which violates the assumption that both files use the same grid. Please ensure that the {prefix} background file has the correct grid.")

            # set the namelist entry containing the path to file to the target path
            self.namelist[namelist_key] = target_file


        if self.remap == "bilinear":
            remap_com = "remapbil"
        elif self.remap == "con2":
            remap_com = "remapcon2"
        else:
            raise ValueError(f"Unsupported remap method: {self.remap}")

        backgrd_files_names = [
            ("F_BACKGRA", "GRAB", vars_gra),
            ("F_BACKSHR", "SHRB", vars_shr),
            ("F_BACKFOR", "FORB", vars_for),
            ("F_BACKCRO", "CROB", vars_cro),
            ("F_BACKURB", "URBB", vars_urb),
        ]

        # set the number of workers/jobs used to prepare the background files
        # sanity checks for self.n_jobs have already been performed in the validation class and initiatlization step of LUT class
        max_workers = min(len(backgrd_files_names), self.n_jobs)

        start_time = time.perf_counter()
        # go through the five different background files and prepare them
        # for namelist_key, prefix, varlist in backgrd_files_names:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [
                executor.submit(
                    _prepare_backgrd,
                    self,
                    namelist_key,
                    prefix,
                    varlist,
                )
                for namelist_key, prefix, varlist in backgrd_files_names
            ]
            for future in futures:
                future.result()
        elapsed_time = time.perf_counter() - start_time
        print(f"Preparation of background files execution time: {elapsed_time:.2f} s")


    def func_prepare_luh2_data(self):
        """
        Prepare the LUH2 data for the selected configuration
        """
        sdir = sfile = tfile = mfile = None
        afile = None
        if self.scenario == "historical":
            sdir = "historic"
            sfile = "states"
            tfile = "transitions"
            mfile = "management"
        elif self.scenario == "historical_high":
            sdir = "historic_high"
            sfile = "states"
            tfile = "transitions"
            mfile = "management"
        elif self.scenario == "historical_low":
            sdir = "historic_low"
            sfile = "states"
            tfile = "transitions"
            mfile = "management"
        elif self.scenario in scenario_dict.keys():
            sdir = f"scenarios/{self.scenario}"
            afile = f"added_tree_cover_input4MIPs_landState_ScenarioMIP_UofMD-{scenario_dict[self.scenario]}-2-1-f_gn_2015-2100"
            sfile = f"multiple-states_input4MIPs_landState_ScenarioMIP_UofMD-{scenario_dict[self.scenario]}-2-1-f_gn_2015-2100"
            tfile = f"multiple-transitions_input4MIPs_landState_ScenarioMIP_UofMD-{scenario_dict[self.scenario]}-2-1-f_gn_2015-2100"
            mfile = f"multiple-management_input4MIPs_landState_ScenarioMIP_UofMD-{scenario_dict[self.scenario]}-2-1-f_gn_2015-2100"
        else:
            raise ValueError(f"Unsupported scenario: {self.scenario}")

        # interpolation
        ext = None
        remap_com = None
        cutting = ""
        if self.grid == "reg025_Europe":
            ext = "NINT"
            remap_com = "invertlat"
            cutting = ""
        else:
            if self.remap == "bilinear":
                ext = "BIL"
                remap_com = "remapbil"
                if self.grid == "EUR-011":
                    cutting = "-selindexbox,2,434,2,434"
                else:
                    cutting = ""
            elif self.remap == "con2":
                ext = "CON2"
                remap_com = "remapcon2"
                if self.grid == "EUR-011":
                    cutting = "-selindexbox,2,434,2,434"
                else:
                    cutting = ""
            else:
                raise ValueError(f"Unsupported remap method: {self.remap}")

        path_region = os.path.join(luhdir, sdir, self.region)
        path_sdir = os.path.join(luhdir, sdir)

        print_section_heading("Selecting variables for transitions")
        ofile = f"{tfile}_{self.syear}_{self.eyear}_{self.region}.nc"
        input_file = f"{datadir}/{tfile}.nc" if not self.path_file_trans else self.path_file_trans

        _t0 = time.time()
        if self.forward:
            self.filter_time_space(input_file, f"{path_sdir}/{self.region}/{ofile}", tf_file_syear)
        else:
            self.filter_time_space(input_file, f"{path_sdir}/{self.region}/{ofile}", th_file_syear)
        print(f"Selecting variables for transitions: filter_time_space execution time: {time.time() - _t0:.2f}s")

        fromto_array = [
            {"varn": "for2urb", "for_1": FOR, "for_2": URB, "outvar_condition": None},
            {"varn": "urb2for", "for_1": URB, "for_2": FOR, "outvar_condition": "primf"},
            {"varn": "for2nfv", "for_1": FOR, "for_2": NFV, "outvar_condition": "primn"},
            {"varn": "for2cro", "for_1": FOR, "for_2": CRO, "outvar_condition": None},
            {"varn": "nfv2for", "for_1": NFV, "for_2": FOR, "outvar_condition": "primf"},
            {"varn": "cro2for", "for_1": CRO, "for_2": FOR, "outvar_condition": "primf"},
            {"varn": "cro2urb", "for_1": CRO, "for_2": URB, "outvar_condition": None},
            {"varn": "urb2cro", "for_1": URB, "for_2": CRO, "outvar_condition": None},
            {"varn": "cro2nfv", "for_1": CRO, "for_2": NFV, "outvar_condition": "primn"},
            {"varn": "nfv2cro", "for_1": NFV, "for_2": CRO, "outvar_condition": None},
            {"varn": "nfv2urb", "for_1": NFV, "for_2": URB, "outvar_condition": None},
            {"varn": "urb2nfv", "for_1": URB, "for_2": NFV, "outvar_condition": "primn"},
            {"varn": "ran2nfv", "for_1": RAN, "for_2": NFV, "outvar_condition": "primn"},
            {"varn": "nfv2ran", "for_1": NFV, "for_2": RAN, "outvar_condition": None},
            {"varn": "ran2for", "for_1": RAN, "for_2": FOR, "outvar_condition": "primf"},
            {"varn": "for2ran", "for_1": FOR, "for_2": RAN, "outvar_condition": None},
            {"varn": "ran2cro", "for_1": RAN, "for_2": CRO, "outvar_condition": None},
            {"varn": "cro2ran", "for_1": CRO, "for_2": RAN, "outvar_condition": None},
            {"varn": "ran2urb", "for_1": RAN, "for_2": URB, "outvar_condition": None},
            {"varn": "urb2ran", "for_1": URB, "for_2": RAN, "outvar_condition": None},
            {"varn": "pas2nfv", "for_1": PAS, "for_2": NFV, "outvar_condition": "primn"},
            {"varn": "nfv2pas", "for_1": NFV, "for_2": PAS, "outvar_condition": None},
            {"varn": "pas2for", "for_1": PAS, "for_2": FOR, "outvar_condition": "primf"},
            {"varn": "for2pas", "for_1": FOR, "for_2": PAS, "outvar_condition": None},
            {"varn": "pas2cro", "for_1": PAS, "for_2": CRO, "outvar_condition": None},
            {"varn": "cro2pas", "for_1": CRO, "for_2": PAS, "outvar_condition": None},
            {"varn": "pas2urb", "for_1": PAS, "for_2": URB, "outvar_condition": None},
            {"varn": "ran2pas", "for_1": RAN, "for_2": PAS, "outvar_condition": None},
            {"varn": "urb2pas", "for_1": URB, "for_2": PAS, "outvar_condition": None},
        ]

        # set the number of workers/jobs used to prepare the LUH2 data
        # sanity checks for self.n_jobs have already been performed in the validation class and initiatlization step of LUT class
        max_workers = min(len(fromto_array), self.n_jobs)
        start_time = time.perf_counter()
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [
                executor.submit(
                    self.fromto,
                    data["varn"],
                    data["for_1"],
                    data["for_2"],
                    tfile,
                    ext,
                    cutting,
                    path_region,
                    remap_com,
                    data["outvar_condition"],
                )
                for data in fromto_array
            ]
            for future in futures:
                future.result()
        elapsed_time = time.perf_counter() - start_time
        print(f"fromto execution time: {elapsed_time:.3f} s")
        # compute states
        print_section_heading("Selecting variables for states")

        _t0 = time.time()
        input_file = f"{datadir}/{sfile}.nc" if not self.path_file_states else self.path_file_states
        cdo.selyear(
            f"{self.syear}/{self.eyear}",
            input=f"{input_file}",
            output=f"{path_sdir}/{self.region}/tmp_{sfile}_{self.syear}_{self.eyear}.nc",
        )
        cdo.sellonlatbox(
            self.reg,
            input=f"-selvar,{vars_state} {path_sdir}/{self.region}/tmp_{sfile}_{self.syear}_{self.eyear}.nc",
            output=f"{path_region}/states_{self.syear}_{self.eyear}_{self.region}.nc",
        )
        if remap_com == "invertlat":
            cdo.invertlat(
                input=f"{path_region}/states_{self.syear}_{self.eyear}_{self.region}.nc",
                output=f"{path_region}/states_{self.syear}_{self.eyear}_{self.grid}.nc",
            )
        elif remap_com == "remapbil":
            cdo.remapbil(
                f"{scriptsdir}/grid_{self.grid}",
                input=f"{path_region}/states_{self.syear}_{self.eyear}_{self.region}.nc",
                output=f"{path_region}/states_{self.syear}_{self.eyear}_{self.grid}.nc",
            )
        elif remap_com == "remapcon2":
            cdo.remapcon2(
                f"{scriptsdir}/grid_{self.grid}",
                input=f"{path_region}/states_{self.syear}_{self.eyear}_{self.region}.nc",
                output=f"{path_region}/states_{self.syear}_{self.eyear}_{self.grid}.nc",
            )
        os.remove(f"{path_sdir}/{self.region}/tmp_{sfile}_{self.syear}_{self.eyear}.nc")
        print(f"Selecting variables for states: block execution time: {time.time() - _t0:.2f}s")

        # compute management
        if self.addtree:
            print_section_heading("Selecting variables for added tree cover")
            _t0 = time.time()
            input_file = f"{datadir}/{afile}.nc" if not self.path_file_addtree else self.path_file_addtree
            cdo.sellonlatbox(
                self.reg,
                input=f"-selyear,{self.syear}/{self.eyear} -selvar,added_tree_cover {input_file}",
                output=f"{path_region}/addtree_{self.syear}_{self.eyear}_{self.region}.nc",
            )
            if remap_com == "invertlat":
                cdo.invertlat(
                    input=f"{path_region}/addtree_{self.syear}_{self.eyear}_{self.region}.nc",
                    output=f"{path_region}/{self.grid}/addtree_{self.syear}_{self.eyear}_{self.grid}.nc",
                )
            elif remap_com == "remapbil":
                cdo.remapbil(
                    f"{scriptsdir}/grid_{self.grid}",
                    input=f"{path_region}/addtree_{self.syear}_{self.eyear}_{self.region}.nc",
                    output=f"{path_region}/{self.grid}/addtree_{self.syear}_{self.eyear}_{self.grid}.nc",
                )
            elif remap_com == "remapcon2":
                cdo.remapcon2(
                    f"{scriptsdir}/grid_{self.grid}",
                    input=f"{path_region}/addtree_{self.syear}_{self.eyear}_{self.region}.nc",
                    output=f"{path_region}/{self.grid}/addtree_{self.syear}_{self.eyear}_{self.grid}.nc",
                )
            print(f"Selecting variables for added tree cover: block execution time: {time.time() - _t0:.2f}s")
        # compute irragtion fraction
        if self.irri:
            print_section_heading("Selecting variables for irrigation")
            _t0 = time.time()
            input_file = f"{datadir}/{mfile}.nc" if not self.path_file_manag else self.path_file_manag
            cdo.sellonlatbox(
                self.reg,
                input=f"-selyear,{self.syear}/{self.eyear} -selvar,{vars_irrig} {input_file}",
                output=f"{path_region}/irri_vars_{self.syear}_{self.eyear}_{self.region}.nc",
            )
            if self.scenario in ["historical", "historical_low", "historical_high"]:
                if remap_com == "invertlat":
                    cdo.invertlat(
                        input=f"-chname,{IRR[0]},irrig_frac -selvar,{IRR[0]} {path_region}/irri_vars_{self.syear}_{self.eyear}_{self.region}.nc",
                        output=f"{path_region}/{self.grid}/irrigation_{self.syear}_{self.eyear}_{self.grid}.nc",
                    )
                elif remap_com == "remapbil":
                    cdo.remapbil(
                        f"{scriptsdir}/grid_{self.grid}",
                        input=f"-chname,{IRR[0]},irrig_frac -selvar,{IRR[0]} {path_region}/irri_vars_{self.syear}_{self.eyear}_{self.region}.nc",
                        output=f"{path_region}/{self.grid}/irrigation_{self.syear}_{self.eyear}_{self.grid}.nc",
                    )
                elif remap_com == "remapcon2":
                    cdo.remapcon2(
                        f"{scriptsdir}/grid_{self.grid}",
                        input=f"-chname,{IRR[0]},irrig_frac -selvar,{IRR[0]} {path_region}/irri_vars_{self.syear}_{self.eyear}_{self.region}.nc",
                        output=f"{path_region}/{self.grid}/irrigation_{self.syear}_{self.eyear}_{self.grid}.nc",
                    )
                cdo.copy(
                    options="-setmisstoc,-999",
                    input=f"{path_region}/{self.grid}/irrigation_{self.syear}_{self.eyear}_{self.grid}.nc",
                    output=f"{path_region}/{self.grid}/irrigation_{self.syear}_{self.eyear}_$grid.nc",
                )
            else:
                if remap_com in ["remapbil", "remapcon2"]:
                    cdo.setmisstoc(
                        -999,
                        input=f"-{remap_com},{scriptsdir}/grid_{self.grid} -varssum -selvar,{vars_crops} {path_region}/states_{self.syear}_{self.eyear}_{self.grid}.nc",
                        output=f"{path_region}/sum_crop_frac.nc",
                    )
                else:
                    cdo.setmisstoc(
                        -999,
                        input=f"-{remap_com} -varssum -selvar,{vars_crops} {path_region}/states_{self.syear}_{self.eyear}_{self.grid}.nc",
                        output=f"{path_region}/sum_crop_frac.nc",
                    )
                # Change variables names
                for n in range(5):
                    if remap_com in ["remapbil", "remapcon2"]:
                        cdo.mul(
                            input=f"-{remap_com},{scriptsdir}/grid_{self.grid} -selvar,{IRR[n]} {path_region}/irri_vars_{self.syear}_{self.eyear}_{self.region}.nc -{remap_com},{scriptsdir}/grid_{self.grid} -selvar,{ICR[n]} {path_region}/states_{self.syear}_{self.eyear}_{self.grid}.nc",
                            output=f"{path_region}/dummy.nc",
                        )
                    else:
                        cdo.mul(
                            input=f"-{remap_com} -selvar,{IRR[n]} {path_region}/irri_vars_{self.syear}_{self.eyear}_{self.region}.nc -{remap_com} -selvar,{ICR[n]} {path_region}/states_{self.syear}_{self.eyear}_{self.grid}.nc",
                            output=f"{path_region}/dummy.nc",
                        )
                    if n == 0:
                        cdo.chname(
                            f"{IRR[0]},irrig_frac",
                            input=f"-selvar,{IRR[0]} {path_region}/dummy.nc",
                            output=f"{path_region}/sum_irri_frac_{self.syear}_{self.eyear}_{self.grid}.nc",
                        )
                    else:
                        cdo.add(
                            input=f"-chname,{IRR[n]},irrig_frac -selvar,{IRR[n]} {path_region}/dummy.nc {path_region}/sum_irri_frac_{self.syear}_{self.eyear}_{self.grid}.nc",
                            output=f"{path_region}/dummy2.nc",
                        )
                        os.rename(
                            f"{path_region}/dummy2.nc",
                            f"{path_region}/sum_irri_frac_{self.syear}_{self.eyear}_{self.grid}.nc",
                        )
                    os.remove(f"{path_region}/dummy.nc")
                cdo.div(
                    input=f"{path_region}/sum_irri_frac_{self.syear}_{self.eyear}_{self.grid}.nc {path_region}/sum_crop_frac.nc",
                    output=f"{path_region}/{self.grid}/irrigation_{self.syear}_{self.eyear}_{self.grid}_2.nc",
                )
                cdo.setmisstoc(
                    "-999",
                    input=f"{path_region}/{self.grid}/irrigation_{self.syear}_{self.eyear}_{self.grid}_2.nc",
                    output=f"{path_region}/{self.grid}/irrigation_{self.syear}_{self.eyear}_{self.grid}.nc",
                )
            print(f"Selecting variables for irrigation: block execution time: {time.time() - _t0:.2f}s")

    def filter_time_space(self, input_file, output_file, file_syear):
        """
        Function to filter files based on spatial and temporal criteria
        """
        # Open transitons file
        with xr.open_dataset(input_file, decode_times=False) as ds:
            # Select the time range
            ds_selected = ds.sel(time=slice(self.syear - file_syear, self.eyear - file_syear))

            # Select the region using longitude and latitude bounds
            lon_min, lon_max, lat_min, lat_max = self.reg.split(",")
            ds_selected = ds_selected.sel(
                lon=slice(float(lon_min), float(lon_max)), lat=slice(float(lat_max), float(lat_min))
            )
            # Save the result to a new NetCDF file
            ds_selected.to_netcdf(output_file)

    def func_prepare_lsm(self):
        """
        Function to create land sea mask file
        """
        with xr.open_dataset(self.namelist["F_LC_IN_REG"]) as pfts_file:
            help_pfts_file = np.zeros((self.xsize, self.ysize, self.npfts), dtype="float32")
            for i in range(self.npfts):
                num = i + 1
                if len(str(num)) > 1:
                    help_pfts_file[:, :, i] = pfts_file[f"var8{num}"].data.T
                else:
                    help_pfts_file[:, :, i] = pfts_file[f"var80{num}"].data.T
        lsm_mask = np.all(help_pfts_file == 0, axis=2)
        lsm_mask = (~lsm_mask).astype(int)
        return lsm_mask

    def func_prepare_pfts_tmp_file(self):
        """
        Prepare the PFTS data for the given grid
        """
        if self.grid == "reg025_Europe":
            ext = "NINT"
            remap_com = "invertlat"
            cutting = ""
        else:
            if self.remap == "bilinear":
                ext = "BIL"
                remap_com = "remapbil"
                if self.grid == "EUR-011":
                    cutting = "-selindexbox,2,434,2,434"
                else:
                    cutting = ""
            elif self.remap == "con2":
                ext = "CON2"
                remap_com = "remapcon2"
                if self.grid == "EUR-011":
                    cutting = "-selindexbox,2,434,2,434"
                else:
                    cutting = ""
        # prepare PFTS
        print_section_heading("Selecting variables for PFTS")
        input_file = self.namelist["F_LC_IN"]
        print(f"Input file: {input_file}")
        with xr.open_dataset(input_file) as ds:
            var8 = True if "var801" in ds.variables else False
        if var8:
            cdo.sellonlatbox(
                self.reg,
                input=f"-selvar,{vars_pfts} {input_file}",
                output=f"{self.namelist['F_LC_IN_REG'].replace('.nc', '_tmp.nc')}",
            )
        else:
            cdo.sellonlatbox(
                self.reg,
                input=f"-selvar,{self.pfts_file_var} {input_file}",
                output=f"{self.namelist['F_LC_IN_REG'].replace('.nc', '_tmp.nc')}",
            )

    def func_prepare_pfts_file(self):
        """
        Prepare the PFTS data for the LUCAS-LUT model for
        the given region
        """
        with xr.open_dataset(f"{self.namelist['F_LC_IN_REG'].replace('.nc', '_tmp.nc')}") as ds:
            var8 = True if "var801" in ds.variables else False
            x_dim = "x" if ds.sizes.get("x") else "lon" if ds.sizes.get("lon") else "rlon"
            y_dim = "y" if ds.sizes.get("y") else "lat" if ds.sizes.get("lat") else "rlat"
            coords = self.reg.split(",")
            lon = np.linspace(float(coords[0]), float(coords[1]), self.xsize)
            lat = np.linspace(float(coords[2]), float(coords[3]), self.ysize)
            year = self.syear if self.forward else self.eyear
            all_pfts_dataset = xr.Dataset()
            for i in range(self.npfts):
                if var8:
                    data_array = xr.DataArray(
                        ds[f"var8{1 + i}"].sel(time=str(year)).data[0, :, :],
                        dims=(y_dim, x_dim),
                        coords={x_dim: lon, y_dim: lat},
                    )
                else:
                    data_array = xr.DataArray(
                        ds[self.pfts_file_var].sel(time=str(year)).data[0, i, :, :],
                        dims=(y_dim, x_dim),
                        coords={x_dim: lon, y_dim: lat},
                    )
                # Assign units to the coordinates
                data_array.coords[x_dim].attrs["units"] = "degrees"
                data_array.coords[y_dim].attrs["units"] = "degrees"
                # Convert to Dataset and specify the variable name
                var_name = "var" + str(800 + i + 1)
                pft_dataset = data_array.to_dataset(name=var_name)
                # Merge into the all_pfts_dataset
                all_pfts_dataset = xr.merge([all_pfts_dataset, pft_dataset])
            # Save the DataArray to a NetCDF file
            all_pfts_dataset.to_netcdf(self.namelist["F_LC_IN_REG"])
        os.remove(f"{self.namelist['F_LC_IN_REG'].replace('.nc', '_tmp.nc')}")

    def func_prepare_mcgrath(self):
        """
        Prepare the McGrath data for the LUT
        """
        # commands for interpolation to given grid
        if self.remap == "bilinear":
            ext = "BIL"
            remap_com = f"remapbil, grid_{self.grid}"
            if self.grid == "EUR-011":
                cutting = "-selindexbox,2,434,2,434"
            else:
                cutting = ""
        else:
            remap_com = ""

        # compute background for LUT classes using zonal mean
        cdo_chname_params = (
            (
                f"maxvegetfrac,{PFT_TeBrEv}",
                f"-vertsum -sellevel,{TeBrEv} {self.namelist['F_MCGRATH']}",
                f"{mcgdir}/{self.lcd}_{self.syear}_{self.eyear}_TeBrEv.nc",
            ),
            (
                f"maxvegetfrac,{PFT_TeBrDec}",
                f"-vertsum -sellevel,{TeBrDec} {self.namelist['F_MCGRATH']}",
                f"{mcgdir}/{self.lcd}_{self.syear}_{self.eyear}_TeBrDec.nc",
            ),
            (
                f"maxvegetfrac,{PFT_ConEv}",
                f"-vertsum -sellevel,{EvCon} {self.namelist['F_MCGRATH']}",
                f"{mcgdir}/{self.lcd}_{self.syear}_{self.eyear}_ConEv.nc",
            ),
            (
                "maxvegetfrac,forest",
                f"-vertsum -sellevel,{TeBrEv},{TeBrDec},{EvCon} {self.namelist['F_MCGRATH']}",
                f"{mcgdir}/{self.lcd}_{self.syear}_{self.eyear}_FOR.nc",
            ),
        )

        def run_cdo_chname(params):
            # helper function to run four different cdo.chname commands in parallel
            Cdo().chname(params[0], input=params[1], output=params[2])

        # run the cdo.chname commands in parallel
        with ThreadPoolExecutor(max_workers=len(cdo_chname_params)) as executor:
            list(executor.map(run_cdo_chname, cdo_chname_params))

        # merge the files TeBrEv, TeBrDec, and ConEv into a single dummy file
        cdo.merge(
            input=f"{mcgdir}/{self.lcd}_{self.syear}_{self.eyear}_TeBrEv.nc {mcgdir}/{self.lcd}_{self.syear}_{self.eyear}_TeBrDec.nc {mcgdir}/{self.lcd}_{self.syear}_{self.eyear}_ConEv.nc",
            output=f"{mcgdir}/{self.lcd}_{self.syear}_{self.eyear}_dummy.nc",
        )

        # set missing values to -999 and remap the dummy file to the target grid
        if self.reg:
            cdo.setmisstoc(
                -999,
                input=f"-remapbil,{scriptsdir}/grid_{self.grid} -sellonlatbox,{self.reg} -div {mcgdir}/{self.lcd}_{self.syear}_{self.eyear}_dummy.nc -varssum {mcgdir}/{self.lcd}_{self.syear}_{self.eyear}_dummy.nc",
                output=f"{mcgdir}/{self.lcd}_{self.syear}_{self.eyear}_ForestBckgrdMcGrath_{self.grid}.nc",
            )
        else:
            cdo.setmisstoc(
                -999,
                input=f"-remapbil,{scriptsdir}/grid_{self.grid} -div {mcgdir}/{self.lcd}_{self.syear}_{self.eyear}_dummy.nc -varssum {mcgdir}/{self.lcd}_{self.syear}_{self.eyear}_dummy.nc",
                output=f"{mcgdir}/{self.lcd}_{self.syear}_{self.eyear}_ForestBckgrdMcGrath_{self.grid}.nc",
            )
        if self.mcgrath_eyear:
            if self.mcgrath_eyear < self.eyear:
                for year in range(self.mcgrath_eyear, self.eyear + 1):
                    cdo.setdate(
                        f"{year}-06-15",
                        input=f"-selyear,2010 {mcgdir}/{self.lcd}_{self.syear}_{self.eyear}_ForestBckgrdMcGrath_{self.grid}.nc",
                        output=f"{mcgdir}/dummy_{year}.nc",
                    )
        cdo.mergetime(
            input=f"{mcgdir}/dummy_????.nc",
            output=f"{mcgdir}/{self.lcd}_{self.mcgrath_eyear}_{self.eyear}_ForestBckgrdMcGrath_{self.grid}.nc",
        )
        cdo.mergetime(
            input=f"{mcgdir}/{self.lcd}_{self.syear}_{self.eyear}_ForestBckgrdMcGrath_{self.grid}.nc {mcgdir}/{self.lcd}_{self.mcgrath_eyear}_{self.eyear}_ForestBckgrdMcGrath_{self.grid}.nc",
            output=f"{mcgdir}/{self.lcd}_{self.syear}_2015_ForestBckgrdMcGrath_{self.grid}.nc",
        )

    def fromto(self, varn, for_1, for_2, tfile, ext, cutting, path, remap_com, outvar_condition=None):
        """
        Combine land-use changes using reclassification
        """
        cdo_ind = Cdo()         # create independent Cdo instance for this method to avoid conflicts with other Cdo instances
        odir = self.grid
        print(f"{for_1} to {for_2}")
        # combine land-use changes using reclassifcation
        ifile = f"{tfile}_{self.syear}_{self.eyear}_{self.region}.nc"
        logfile = f"{tfile}_{self.syear}_{self.eyear}_{self.region}.log"
        ofile = f"transitions_{self.syear}_{self.eyear}_{self.region}_{varn}"
        cdo_ind.mulc(0, input=f"-selvar,primf_to_urban {path}/{ifile}", output=f"{path}/dummy_{varn}.nc")
        for inivar in for_1:
            for outvar in for_2:
                if not outvar_condition or outvar != outvar_condition:
                    cdo_ind.add(
                        input=f"-selvar,{inivar}_to_{outvar} {path}/{ifile} {path}/dummy_{varn}.nc",
                        output=f"{path}/{ofile}.nc",
                    )
                    cdo_ind.chname(
                        f"{inivar}_to_{outvar},{varn}", input=f"{path}/{ofile}.nc", output=f"{path}/dummy_{varn}.nc"
                    )
        # shutil.move(f"{path}/dummy_{varn}.nc", f"{path}/{ofile}.nc")
        if remap_com == "invertlat":
            cdo_ind.invertlat(input=f"{path}/dummy_{varn}.nc", output=f"{path}/{self.grid}/{ofile}_{ext}_{self.grid}_2.nc")
        elif remap_com == "remapbil":
            cdo_ind.remapbil(
                f"{scriptsdir}/grid_{self.grid}",
                input=f"{path}/dummy_{varn}.nc",
                output=f"{path}/{self.grid}/{ofile}_{ext}_{self.grid}_2.nc",
            )
        elif remap_com == "remapcon2":
            cdo_ind.remapcon2(
                f"{scriptsdir}/grid_{self.grid}",
                input=f"{path}/dummy_{varn}.nc",
                output=f"{path}/{self.grid}/{ofile}_{ext}_{self.grid}_2.nc",
            )
        cdo_ind.copy(
            input=f"{cutting} -setmisstoc,-999. {path}/{self.grid}/{ofile}_{ext}_{self.grid}_2.nc",
            output=f"{path}/{self.grid}/{ofile}_{ext}_{self.grid}.nc",
            options="-f nc",
        )
        os.remove(f"{path}/{self.grid}/{ofile}_{ext}_{self.grid}_2.nc")
        os.remove(f"{path}/dummy_{varn}.nc")
        os.remove(f"{path}/{ofile}.nc")
