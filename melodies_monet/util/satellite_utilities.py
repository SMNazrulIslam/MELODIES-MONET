# SPDX-License-Identifier: Apache-2.0
#
# File started by Maggie Bruckner. 
# Contains satellite specific pairing operators
import numpy as np
import pandas as pd
import xarray as xr

def vertical_regrid(input_press, input_values, output_press):
    '''
    This function uses interp1d to regrid vertical layers in a 3D array
    
    Function requires:
        input_press = input pressure levels in hPa and same dimensions as input_values (lon, lat, alt)
        input_values = Dataarray of input values to be regridded (lon, lat, alt)
        output_press = output pressure levels in hPa, dimensions are the same as input values, except for the altitude (lon, lat, newalt)
        
    Function Returns:
        regrid_array = the data regridded to the new pressure levels

    '''
    from scipy import interpolate
    
    out_array = np.full_like(output_press,np.nan)
    for y in range (input_press.shape[0]):
        # Longitude values
        for x in range (input_press.shape[1]):
            xx = input_press[y,x,:]
            yy = input_values[y,x,:]
            xnew = output_press[y,x,:]
            f = interpolate.interp1d(xx, yy, fill_value="extrapolate")

            out_array[y,x,:] = f(xnew)
    return out_array

def mod_to_overpasstime(modobj,opass_tms,partial_col=None):
    '''
    Interpolate model to satellite overpass time.

    Parameters
    ----------

    modobj : xarray.Dataset
        model data
    opass_tms : pandas.DatetimeIndex
        satellite overpass local time
    partial_col : str
        variable to calculate partial columns for
    Output
    ------
    outmod : xarray.Dataset 
        revised model data at local overpass time
    '''

    nst, = opass_tms.shape
    # nmt, = modobj.time.shape
    # ny,nx = modobj.longitude.shape
    
    # Determine local time offset
    local_utc_offset = (modobj['longitude']/15).round().astype('timedelta64[h]')
    # initialize local time as variable
    modobj['localtime'] = modobj['time'] + local_utc_offset

    # initialize new model object with satellite datetimes
    outmod = []

    for ti in np.arange(nst):
        # Apply filter to select model data within +/- 1 output time step of the overpass time
        tempmod = modobj.where(np.abs(modobj['localtime'] - opass_tms[ti].to_datetime64()) < (modobj.time[1] - modobj.time[0]))
        
        # determine factors for linear interpolation in time
        tfac = 1 - (np.abs(tempmod['localtime'] - opass_tms[ti].to_datetime64())/(modobj.time[1] - modobj.time[0]))
        tempmod = tempmod.drop_vars('localtime')
        # Carry out time interpolation
        ## Note regarding current behavior: will only carry out time interpolation if at least 2 model timesteps
        outmod.append((tfac*tempmod).sum(dim='time', min_count=2,keep_attrs=True))
    #print(outmod)
    outmod = xr.concat(outmod,dim='time')
    outmod['time'] = (['time'],opass_tms)
    
    if partial_col:
        from melodies_monet.util.tools import calc_partialcolumn        
        outmod[f'{partial_col}_col'] = calc_partialcolumn(outmod,var=partial_col)
        
    return outmod

def check_timestep(model_data,obs_data):
    ''' When pairing to level 3 data, model data may need to be aggregated to observation timestep.
        This function checks if the model data and observation data have the same timestep. Model data 
        is aggregated to observation timestep. Assumes level 3 data has a monthly or daily timestep and 
        that the model data is higher frequency or same frequency.
    '''

    # check if l3 is daily
    timestep = xr.infer_freq(obs_data.time.dt.round('D'))
    # if not daily, check if l3 is monthly
    if timestep != 'D':
        timestep = xr.infer_freq(pd.to_datetime(obs_data.time.dtstrftime('%Y-%m')))
    if timestep == 'D' or timestep == 'MS':
        print('Aggregating model to observation timestep')
        return model_data.resample(time=timestep).mean()
    else:
        print('Timestep check and model resample failed')
        raise

def mopitt_l3_pairing(model_data,obs_data,co_ppbv_varname,global_model=True):
    ''' Calculate model CO column, with MOPITT averaging kernel applied.
    '''
    try:
        import xesmf as xe
    except ImportError:
        print('satellite_utilities: xesmf module not found')
        raise
    
    ## Check if obs are monthly or daily
    if obs_data.attrs['monthly']:
        # if obs_data is monthly, take monthly mean of model data
        model_obstime = model_data.resample(time='MS').mean()
        filtstr = '%Y-%m'
    elif not obs_data.attrs['monthly']:
        # obs_data is daily, so model and obs seem to be on same time step
        model_obstime = model_data
        filtstr = '%Y-%m-%d'
    else:
        # check frequency of model data 
        # Should not get here.
        tstep = xr.infer_freq(model_data.time.dt.round('D'))
        if tstep == 'MS' or tstep == 'M':
            model_obstime = model_data
            filtstr = '%Y-%m'
        else:
            print('Time resolution of model data and MOPITT data is incompatible')
            raise
        
    # initialize regridder for horizontal interpolation 
    # from model grid to MOPITT grid
    grid_adjust = xe.Regridder(model_obstime[['latitude','longitude']],obs_data[['lat','lon']],
                               'bilinear',periodic=global_model,unmapped_to_nan=True)
    co_model_regrid = grid_adjust(model_obstime[co_ppbv_varname])
    pressure_model_regrid = grid_adjust(model_obstime['pres_pa_mid']/100.)
    
    # enforce dimension order as (time,lat,lon,z)
    co_model_regrid = co_model_regrid.transpose('time','lon','lat','z')
    pressure_model_regrid = pressure_model_regrid.transpose('time','lon','lat','z')
    
    # vertical regrid of model to satellite
    co_regrid = xr.full_like(obs_data['pressure'], np.nan)
    # MEB: loop over time outside of regrid lowers memory usage
    for t in range(obs_data.time.size):
        obs_day = obs_data.time[t].dt.strftime(filtstr)
        co_regrid[t] = vertical_regrid(pressure_model_regrid.sel(time=obs_day).values.squeeze(), 
                                       co_model_regrid.sel(time=obs_day).values.squeeze(), 
                                       obs_data['pressure'][t].values)
    
    # apply AK
    ## log apriori and model data
    log_ap = np.log10(obs_data['apriori_prof'])
    log_mod = np.log10(co_regrid)
    diff_arr = log_mod-log_ap
    ## smooth/apply ak
    smoothed = obs_data['apriori_col'] + (obs_data['ak_col']*diff_arr).sum(dim='alt', min_count=1)
    
    # Add variable name to smoothed model dataarray, combine with obs_data
    smoothed = smoothed.rename(co_ppbv_varname+'_column_model')
    ds = xr.merge([smoothed,obs_data.copy(deep=True)]) 
    
    # Apply scaling to drop scientific notation (x10^{18} molec/cm2 instead of molec/cm2)
    ##  Taylor plot doesn't work if don't do this.
    ds[co_ppbv_varname+'_column_model'] /= 1e18
    ds[co_ppbv_varname+"_column_model"] = ds[co_ppbv_varname+'_column_model'].assign_attrs(units='$10^{18} molec./cm^{2}$')
    ds['column'] /= 1e18
    ds["column"] = ds['column'].assign_attrs(units='$10^{18} molec./cm^{2}$')
    
    # rename dims from lon/lat to x/y for consistency with other datasets
    ds = ds.rename_dims({'lat':'x','lon':'y'})
    # Makde lat/lon coordinates 2d
    lat_2d,lon_2d = np.meshgrid(ds.lat,ds.lon)
    ds['latitude'] = (['y','x'],lat_2d)
    ds['longitude'] = (['y','x'],lon_2d)
    ds = ds.reset_coords().set_coords(['latitude','longitude','time','alt'])
    return ds    

def omps_l3_daily_o3_pairing(model_data,obs_data,ozone_ppbv_varname):
    '''Calculate model ozone column from model ozone profile in ppbv. Move data from model grid 
        to 1x1 degree OMPS L3 data grid. Following data grid matching, take daily mean for model data.
    '''
    try:
        import xesmf as xe
    except ImportError:
        print('satellite_utilities: xesmf module not found')
        raise
    
    # factor for converting ppbv profiles to DU column
    # also requires conversion of dp from Pa to hPa
    du_fac = 1.0e-5*6.023e23/28.97/9.8/2.687e19
    column = (du_fac*(model_data['dp_pa']/100.)*model_data[ozone_ppbv_varname]).sum('z')
    
    # initialize regrid and apply to column data
    grid_adjust = xe.Regridder(model_data[['latitude','longitude']],obs_data[['latitude','longitude']],'bilinear',periodic=True)
    mod_col_obsgrid = grid_adjust(column)
    # Aggregate time-step to daily means
    daily_mean = mod_col_obsgrid.resample(time='1D').mean()
    # change dimension name for date to time
    daily_mean = daily_mean.rename(ozone_ppbv_varname)

    return xr.merge([daily_mean,obs_data])

def space_and_time_pairing(model_data,obs_data,pair_variables):
    '''Bilinear spatial and temporal satellite pairing code. 
    Assumes model data has (time,pressure,latitude,longitude) dimensions.
    Assumes observation data contains fields named time, pressure, latiutde, and longitude.
    
    
    *** need to make setup work for surface/1z fields, as some pairing requires surface pressure field *** 
    '''
    try:
        import xesmf as xe
    except ImportError:
        print('satellite_utilities: xesmf module not found')
        raise
    mod_nf,mod_nz,mod_nx,mod_ny = model_data[pair_variables[0]].shape # assumes model data is structured (time,z,lon,lat). lon/lat dimension order likely unimportant
    # obs_nz = obs_data['pressure'].shape # assumes 1d pressure field in observation set
    obs_nx,obs_ny = obs_data['longitude'].shape # assumes 2d lat/lon fields in observation set
    # initialize dictionary and arrays for interpolated model data
    ds = {i:np.zeros((mod_nz,obs_nx,obs_ny)) for i in pair_variables}
    
    # loop over model time steps
    for f in range(mod_nf):
        
        # set index for observation data less than 1 model timestep from working model file.
        tindex = np.where(np.abs(obs_data.time - model_data.time[f]) <= (model_data.time[1]-model_data.time[0]))[0]
        
        # if there is observation data within the selected time range, proceed with pairing
        if len(tindex):
            # initialize spatial regridder (model lat/lon to satellite swath lat/lon)
            # dimensions of new variables will be (time, z, satellite_x, satellite_y)
            regridr = xe.Regridder(model_data.isel(time=f),obs_data[['latitude','longitude']].sel(x=tindex),'bilinear') # standard bilinear spatial regrid. 
            
            # regrid for each variable in pair_variables
            for j in pair_variables:
                interm_var = regridr(model_data[j][f])
                
                # apply  time interpolation
                if f == (mod_nf-1):
                #    print('last')
                    t2 = np.where((obs_data.time[tindex] >= model_data.time[f]))[0]
                    ds[j][:,tindex[t2]] = interm_var[:,t2].values

                    tind_2 = np.where((obs_data.time[tindex] < model_data.time[f]) & 
                                      (np.abs(obs_data.time[tindex] - model_data.time[f]) <= (model_data.time[1]-model_data.time[0])))[0]
                    tfac1 = 1-(np.abs(model_data.time[f] - obs_data.time[tindex[tind_2]])/(model_data.time[1]-model_data.time[0]))

                    ds[j][:,tindex[tind_2]] += np.expand_dims(tfac1.values,axis=1)*interm_var[:,tind_2].values
                
                elif f == (0):
                #    print('first')
                    t2 = np.where((obs_data.time[tindex] <= model_data.time[f]))[0]
                    ds[j][:,tindex[t2],:] = interm_var[:,t2].values
                    
                    tind_2 = np.where((obs_data.time[tindex] > model_data.time[f]) & 
                                      (np.abs(obs_data.time[tindex] - model_data.time[f]) <= (model_data.time[1]-model_data.time[0])))[0]
                    tfac1 = 1-(np.abs(model_data.time[f] - obs_data.time[tindex[tind_2]])/(model_data.time[1]-model_data.time[0]))

                    ds[j][:,tindex[tind_2],:] += np.expand_dims(tfac1.values,axis=1)*interm_var[:,tind_2,:].values
                   
                else:


                    tfac1 = 1-(np.abs(model_data.time[f] - obs_data.time[tindex])/(model_data.time[1]-model_data.time[0]))
                    
                    ds[j][:,tindex,:] += np.expand_dims(tfac1.values,axis=1)*interm_var.values
    return ds

def omps_nm_pairing(model_data,obs_data,ozone_ppbv_varname):
    'Pairs model ozone mixing ratio with OMPS nadir mapper retrievals. Calculates column without applying apriori'
 
    print('pairing without applying averaging kernel')

    if len(ozone_ppbv_varname) != 1:
        print('ozone_ppbv_varname has more than one entry')

    
    du_fac = 1.0e-5*6.023e23/28.97/9.8/2.687e19 # conversion factor; moves model from ppbv to dobson
    pair_variables = ['dp_pa',ozone_ppbv_varname[0]]
    paired_ds = space_and_time_pairing(model_data,obs_data,pair_variables)
    
    # calculate ozone column, no averaging kernel or apriori applied.
    col = np.nansum(du_fac*(paired_ds['dp_pa']/100.)*paired_ds[ozone_ppbv_varname[0]],axis=0) # new dimensions will be (satellite_x, satellite_y)
    ds = xr.Dataset({ozone_ppbv_varname[0]: (['time','y'],col),
                     'ozone_column':(['time','y'],obs_data.ozone_column.values)
                               },
                    coords={
                        'longitude':(['time','y'],obs_data['longitude'].values),
                        'latitude':(['time','y'],obs_data['latitude'].values),
                        'time':(['time'],obs_data.time.values),
                    })    

    return ds
                                                                            
                                                                            

def omps_nm_pairing_apriori(model_data,obs_data,ozone_ppbv_varname):
    'Pairs model ozone mixing ratio data with OMPS nm. Applies satellite apriori column to model observations.'
    try:
        import xesmf as xe
    except ImportError:
        print('satellite_utilities: xesmf module not found')
        raise

    du_fac = 1.0e-5*6.023e23/28.97/9.8/2.687e19 # conversion factor; moves model from ppbv to dobson
    
    print('pairing with averaging kernel application')
                     
    # Grab necessary shape information
    nf,nz_m,nx_m,ny_m = model_data[ozone_ppbv_varname[0]].shape
    nx,ny = obs_data.ozone_column.shape
    ## initialize intermediates for use in calculating column
    pressure_temp = np.zeros((nz_m,nx,ny))
    ozone_temp = np.zeros((nz_m,nx,ny))
    sfc = np.zeros((nx,ny))
    ## loop over model time steps
    for f in range(nf):
        
        tindex = np.where(np.abs(obs_data.time - model_data.time[f]) <= (model_data.time[1]-model_data.time[0]))[0]
        if len(tindex):
            # regrid spatially (model lat/lon to satellite swath lat/lon)
            regridr = xe.Regridder(model_data.isel(time=f),obs_data[['latitude','longitude']].sel(x=tindex),'bilinear')
            regrid_oz = regridr(model_data[ozone_ppbv_varname[0]][f])
            regrid_p = regridr(model_data['pres_pa_mid'][f]) # this one should be pressure variable (for the interpolation).
            sfp = regridr(model_data['surfpres_pa'][f])
            # fixes for observations before/after model time range.
            if f == (nf-1):
                t2 = np.where((obs_data.time[tindex] >= model_data.time[f]))[0]
                ozone_temp[:,tindex[t2],:] = regrid_oz[:,t2,:].values
                pressure_temp[:,tindex[t2],:] = regrid_p[:,t2,:].values
                sfc[t2,:] = sfp[t2,:].values 
                tind_2 = np.where((obs_data.time[tindex] < model_data.time[f]) & 
                                  (np.abs(obs_data.time[tindex] - model_data.time[f]) <= (model_data.time[1]-model_data.time[0])))[0]
                tfac1 = 1-(np.abs(model_data.time[f] - obs_data.time[tindex[tind_2]])/(model_data.time[1]-model_data.time[0]))

                ozone_temp[:,tindex[tind_2],:] += np.expand_dims(tfac1.values,axis=1)*regrid_oz[:,tind_2,:].values
                pressure_temp[:,tindex[tind_2],:] += np.expand_dims(tfac1.values,axis=1)*regrid_p[:,tind_2,:].values
                sfc[tindex[tind_2],:] += np.expand_dims(tfac1.values,axis=1)*sfp[tind_2,:].values
            elif f == 0:
                t2 = np.where((obs_data.time[tindex] <= model_data.time[f]))[0]
                ozone_temp[:,tindex[t2],:] = regrid_oz[:,t2,:].values
                pressure_temp[:,tindex[t2],:] = regrid_p[:,t2,:].values
                sfc[tindex[t2],:] = sfp[t2,:].values 
                tind_2 = np.where((obs_data.time[tindex] > model_data.time[f]) & 
                                  (np.abs(obs_data.time[tindex] - model_data.time[f]) <= (model_data.time[1]-model_data.time[0])))[0]
                tfac1 = 1-(np.abs(model_data.time[f] - obs_data.time[tindex[tind_2]])/(model_data.time[1]-model_data.time[0]))
                ozone_temp[:,tindex[tind_2],:] += np.expand_dims(tfac1.values,axis=1)*regrid_oz[:,tind_2,:].values
                pressure_temp[:,tindex[tind_2],:] += np.expand_dims(tfac1.values,axis=1)*regrid_p[:,tind_2,:].values
                sfc[tind_2,:] += np.expand_dims(tfac1.values,axis=1)*sfp[tind_2,:].values
            else:
                tfac1 = 1-(np.abs(model_data.time[f] - obs_data.time[tindex])/(model_data.time[1]-model_data.time[0]))
                ozone_temp[:,tindex,:] += np.expand_dims(tfac1.values,axis=1)*regrid_oz.values
                pressure_temp[:,tindex,:] += np.expand_dims(tfac1.values,axis=1)*regrid_p.values
                sfc[tindex,:] += np.expand_dims(tfac1.values,axis=1)*sfp.values
    # Interpolate model data to satellite pressure levels
    from wrf import interplevel
    # note: for interpolation in pressure coordinates to work, z dimension must be such that the smallest 
    # pressure is on the bottom. With Melodies-Monet model datasets, this requires flipping the z dimension 
    # as the model readers are set up to ensure the surface is at index 0. 
    ozone_satp = interplevel(ozone_temp[::-1],pressure_temp[::-1]/100.,obs_data.pressure,missing=np.nan)
    ozone_satp = ozone_satp.values
    
    ozone_satp[np.isnan(ozone_satp)] = 0
    oz = np.zeros_like(obs_data.ozone_column.values)
    
    nl,n1,n2 = ozone_satp.shape
    
    # delta pressure calculation for satellite pressure midlevels
    p = obs_data.pressure.values
    shift_down = np.roll(p,-1)
    shift_down[-1] =0

    shift_up = np.roll(p,1)
    band = (shift_up-p)/2+(p-shift_down)/2
   
    band[0] = (p-shift_down)[0]/2

    band[-1] = (shift_up-p)[-1]/2 + (p-shift_down)[-1]
    for i in range(nl):
        
        if i != 0:
            dp = band[i]
        else:
            sfc[sfc == 0] = np.nan
            dp = np.abs(sfc/100. - obs_data.pressure[i].values) + band[i]

        add = du_fac*dp*ozone_satp[i]
        eff = obs_data.layer_efficiency[:,:,i].values
        ap = obs_data.apriori[:,:,i].values
        oz = oz + ap*(1-eff) + (eff)*(add)
 
    ds = xr.Dataset({ozone_ppbv_varname[0]: (['time','y'],oz),
                     'ozone_column':(['time','y'],obs_data.ozone_column.values)
                               },
                    coords={
                        'longitude':(['time','y'],obs_data['longitude'].values),
                        'latitude':(['time','y'],obs_data['latitude'].values),
                        'time':(['time'],obs_data.time.values),
                    })
    return ds


## code to pairing CrIS NH3 and UFSChem model outputs

def _standardize_cris_swath_dims_new(obs_data):
    """
    Ensure CrIS swath dimensions are consistent.
    """
    ds = obs_data

    if 'xtrack' in ds.dims and 'y' not in ds.dims:
        ds = ds.rename({'xtrack': 'y'})

    if 'Latitude' in ds and 'latitude' not in ds:
        ds = ds.rename({'Latitude': 'latitude'})
    if 'Longitude' in ds and 'longitude' not in ds:
        ds = ds.rename({'Longitude': 'longitude'})

    return ds

def _get_valid_model_time_indices_cris(model_data, obs_swath):
    """
    Return all model time indices within +/- 1 hour of any CrIS pixel UTC hour.
    Requires:
        obs_swath["utc_hour"] : CrIS pixel UTC hour
        model_data["time_utc_hour"]: model UTC hour

    Returns:
        valid_idx : list of model time indices
    """
    import numpy as np

    obs_swath = _standardize_cris_swath_dims_new(obs_swath)

    cris_hours = obs_swath["utc_hour"].values.astype(int)
    model_hours = model_data["time_utc_hour"].values.astype(int)

    valid_idx = []

    for i, mh in enumerate(model_hours):
        diff = np.abs(cris_hours - mh)

        # handle day boundary, e.g., 23 and 00 are 1 hour apart
        diff = np.minimum(diff, 24 - diff)

        if np.any(diff <= 1):
            valid_idx.append(i)

    return valid_idx

def _select_cris_swath_for_model_hour(obs_swath, model_hour):
    """
    Select CrIS pixels within +/- 1 hour of one model UTC hour.

    Requires:
        obs_swath["utc_hour"] : CrIS pixel UTC hour

    Returns:
        obs_sub : CrIS swath subset for this model hour
            or None if no pixels are found
    """
    import numpy as np

    obs_swath = _standardize_cris_swath_dims_new(obs_swath)

    cris_hours = obs_swath["utc_hour"].values.astype(int)

    diff = np.abs(cris_hours - int(model_hour))

    # handle day boundary, e.g., 23 and 00 are 1 hour apart
    diff = np.minimum(diff, 24 - diff)

    swath_idx = np.where(diff <= 1)[0]

    if len(swath_idx) == 0:
        return None

    return obs_swath.isel(time=swath_idx)


def _select_model_time_within_1hr(model_data, obs_swath):
    """
    Select model time within ±1 hour of satellite overpass.
    """
    import numpy as np

    times = obs_swath.time.values

    if len(times) == 0:
        return None

    #Use central time instead of np.medican (datetime safe)
    t_center = times[len(times)//2]

    model_times = model_data.time.values
    time_diff = np.abs(model_times - t_center)

    valid_idx = np.where(time_diff <= np.timedelta64(1, 'h'))[0]

    if len(valid_idx) == 0:
        return None

    f = valid_idx[np.argmin(time_diff[valid_idx])]
    return model_data.isel(time=f)

def _compute_pixel_level_satellite_adjustment_new(model_data_t, obs_swath, obs_nh3_var):
    """
    Lower-memory version.

    Returns
    -------
    obs_total : np.ndarray, shape (n_pix,)
    Observed total column per pixel
    model_total_raw : np.ndarray, shape (n_pix,)
    Model total column in satellite layers before AK correction
    model_total_new : np.ndarray, shape (n_pix,)
    Model total column in satellite layers after AK correction
    """
    import gc
    import numpy as np
    import xarray as xr
    import xesmf as xe

    g = np.float32(9.80665) # m s-2
    mw_dryair = np.float32(28.97e-3) # kg mol-1
    ppb_to_molmol = np.float32(1e-9)

    # ----------------------------------------------------------
    # 0. Standardize / flatten observation arrays
    # ----------------------------------------------------------
    obs_swath = _standardize_cris_swath_dims_new(obs_swath)

    obs_lat = np.asarray(obs_swath["latitude"].data, dtype=np.float32).ravel()
    obs_lon = np.asarray(obs_swath["longitude"].data, dtype=np.float32).ravel()

    sat_presmid_pa = np.asarray(obs_swath["PressureLevel"].data, dtype=np.float32)
    sat_presmid_pa = sat_presmid_pa * np.float32(100.0)  #since model pressure is pa, satellite pressure is converted to pa from hPa

    nh3_prior = np.asarray(obs_swath["nh3_apriori"].data, dtype=np.float32)
    ak_obs = np.asarray(obs_swath["AveragingKernel"].data, dtype=np.float32)
    obs_total = np.asarray(obs_swath[obs_nh3_var].data, dtype=np.float32).ravel()
    pwf_col = np.asarray(obs_swath["PWF_col"].data, dtype=np.float32)
    col_dry_air = np.asarray(obs_swath["col_DRY_air"].data, dtype=np.float32)
    n_pix = obs_lat.size
    n_sat_lev = sat_presmid_pa.shape[1]

    if nh3_prior.shape != ak_obs.shape:
        raise ValueError(
            f"nh3_apriori shape {nh3_prior.shape} and AveragingKernel shape {ak_obs.shape} do not match"
        )
    if sat_presmid_pa.shape != nh3_prior.shape:
        raise ValueError(
            f"Pressurelevel shape {sat_presmid_pa.shape} and nh3_apriori shape {nh3_prior.shape} do not match"
        )

    # ----------------------------------------------------------
    # 1. Find model variable names
    # ----------------------------------------------------------
    def _pick_name(ds, candidates):
        for name in candidates:
            if name in ds:
                return name
        raise KeyError(f"None of these variables found: {candidates}")

    # model vertical pressure midpoint [Pa]
    pres_name = _pick_name(model_data_t, ["pres_pa_mid", "presmid", "pressure_mid"])
    # model layer pressure thickness [Pa]
    dp_name = _pick_name(model_data_t, ["dp", "dpres", "pressure_thickness"])
    # model NH3 mixing ratio [ppb preferred]
    nh3_name = _pick_name(model_data_t, ["nh3layer_ppb", "nh3_layer_ppb", "nh3_layer_mr", "nh3_ppb"])

    # latitude / longitude
    lat_name = "latitude" if "latitude" in model_data_t else "lat"
    lon_name = "longitude" if "longitude" in model_data_t else "lon"

    # ----------------------------------------------------------
    # 2. Pull model arrays as float32
    # model_data_t should be ONE model time already
    # ----------------------------------------------------------
    mod_lat2d = np.asarray(model_data_t[lat_name].data, dtype=np.float32)
    mod_lon2d = np.asarray(model_data_t[lon_name].data, dtype=np.float32)

    mod_pres = model_data_t[pres_name].astype(np.float32)
    mod_dp = model_data_t[dp_name].astype(np.float32)
    mod_nh3 = model_data_t[nh3_name].astype(np.float32)

    # remove time dimension if still present
    if mod_pres.ndim == 4:
        mod_pres = mod_pres.isel({mod_pres.dims[0]: 0})
    if mod_dp.ndim == 4:
        mod_dp = mod_dp.isel({mod_dp.dims[0]: 0})
    if mod_nh3.ndim == 4:
        mod_nh3 = mod_nh3.isel({mod_nh3.dims[0]: 0})

    lev_dim = mod_pres.dims[0]
    n_mod_lev = mod_pres.sizes[lev_dim]

    # ----------------------------------------------------------
    # 3. Make longitude convention consistent
    # ----------------------------------------------------------
    if np.nanmax(mod_lon2d) > 180:
        obs_lon = np.where(obs_lon < 0, obs_lon + 360, obs_lon).astype(np.float32, copy=False)
    else:
        obs_lon = np.where(obs_lon > 180, obs_lon - 360, obs_lon).astype(np.float32, copy=False)

    # ----------------------------------------------------------
    # 4. Regrid model profiles to observation pixels
    # Memory saver: regrid ONE LEVEL at a time
    # ----------------------------------------------------------
    src_grid = {"lon": mod_lon2d, "lat": mod_lat2d}
    dst_grid = {"lon": obs_lon, "lat": obs_lat}

    regrid = xe.Regridder(
        src_grid,
        dst_grid,
        "nearest_s2d",
        locstream_out=True,
        reuse_weights=False,
    )

    mod_pres_pix = np.full((n_pix, n_mod_lev), np.nan, dtype=np.float32)
    mod_dp_pix = np.full((n_pix, n_mod_lev), np.nan, dtype=np.float32)
    mod_nh3_pix = np.full((n_pix, n_mod_lev), np.nan, dtype=np.float32)

    for k in range(n_mod_lev):
        mod_pres_pix[:, k] = np.asarray(
            regrid(mod_pres.isel({lev_dim: k}).data),
            dtype=np.float32,
        )
        mod_dp_pix[:, k] = np.asarray(
            regrid(mod_dp.isel({lev_dim: k}).data),
            dtype=np.float32,
        )
        mod_nh3_pix[:, k] = np.asarray(
            regrid(mod_nh3.isel({lev_dim: k}).data),
            dtype=np.float32,
        )

    del mod_pres, mod_dp, mod_nh3
    gc.collect()

    # ----------------------------------------------------------
    # 5. Vertical interpolation and AK correction
    # Memory saver: process in chunks and only store final totals
    # ----------------------------------------------------------
    model_total_raw = np.full(n_pix, np.nan, dtype=np.float32)
    model_total_new = np.full(n_pix, np.nan, dtype=np.float32)

    chunk_size = 5000

    for i0 in range(0, n_pix, chunk_size):
        i1 = min(i0 + chunk_size, n_pix)

        for i in range(i0, i1):
            p_sat = sat_presmid_pa[i, :]
            prior_i = nh3_prior[i, :]
            ak_i = ak_obs[i, :]
            pwf_i = pwf_col[i, :]
            col_dry_air_i = col_dry_air[i]

            p_mod = mod_pres_pix[i, :]
            dp_mod = mod_dp_pix[i, :]
            nh3_mod = mod_nh3_pix[i, :]

            valid = (
                np.isfinite(p_mod) & np.isfinite(dp_mod) & np.isfinite(nh3_mod) &
                (p_mod > 0) & (dp_mod > 0)
            )

            if valid.sum() < 2:
                continue

            p_mod = p_mod[valid]
            dp_mod = dp_mod[valid]
            nh3_mod = nh3_mod[valid]

            # sort model profile by pressure ascending for np.interp
            srt = np.argsort(p_mod)
            p_mod = p_mod[srt]
            dp_mod = dp_mod[srt]
            nh3_mod = nh3_mod[srt]*ppb_to_molmol  #model ppb to mol/mol

            x_mod = np.log(p_mod)

            nh3_interp = np.full(n_sat_lev, np.nan, dtype=np.float32)
            dp_interp = np.full(n_sat_lev, np.nan, dtype=np.float32)

            sat_ok = np.isfinite(p_sat) & (p_sat > 0)
            if sat_ok.sum() == 0:
                continue

            x_sat = np.log(p_sat[sat_ok])

            in_range = (x_sat >= x_mod[0]) & (x_sat <= x_mod[-1])
            if in_range.any():
                nh3_tmp = np.interp(x_sat[in_range], x_mod, nh3_mod).astype(np.float32)
                dp_tmp = np.interp(x_sat[in_range], x_mod, dp_mod).astype(np.float32)

                sat_idx = np.where(sat_ok)[0][in_range]
                nh3_interp[sat_idx] = nh3_tmp
                dp_interp[sat_idx] = dp_tmp

            # dry air moles per satellite layer
            drylayer_mol = (dp_interp / g) / mw_dryair # mol m-2
            drylayer_mol_total = np.nansum(drylayer_mol)
            
            #print(drylayer_mol)  
            model_layer_raw = nh3_interp   #unit mol/mol
            
            # AK correction in satellite layer space
    
            prior_i = np.nan_to_num(prior_i, nan=0.0) #replace all nun with zeros
            ak_i = np.nan_to_num(ak_i, nan=0.0)
            model_layer_raw = np.nan_to_num(model_layer_raw, nan=0.0)
            pwf_i = np.nan_to_num(pwf_i, nan=0.0)
            pwf_i_i = pwf_i * col_dry_air_i  #unit of pwf_i_i is mol/m2
            model_layer_new = np.dot(pwf_i_i,prior_i) + np.dot(ak_i, (model_layer_raw - prior_i))  #following summary product guide line 
            #https://docserver.gesdisc.eosdis.nasa.gov/public/project/TROPESS/User_Guides/TROPESS-NH3_L2_Product_Quick_Start_User_Guide_Summary_only.pdf
            #final unit of model_layer_new is in mol/m2
            

            # model layer column before AK correction
            model_layer_raw = nh3_interp * drylayer_mol # mol m-2
            
            # AK correction in satellite layer space
            #model_layer_new =  model_layer_new * drylayer_mol

            model_total_raw[i] = np.nansum(model_layer_raw, dtype=np.float32)
            #model_total_new[i] = np.nansum(model_layer_new, dtype=np.float32)
            model_total_new[i] = model_layer_new 
        gc.collect()

    # ----------------------------------------------------------
    # 6. Cleanup
    # ----------------------------------------------------------
    del mod_pres_pix, mod_dp_pix, mod_nh3_pix
    gc.collect()

    return obs_total, model_total_raw, model_total_new

def cris_l2_nh3_pairing_apriori_new(model_data,obs_swath,model_var_list,obs_nh3_var="nh3_totalcolumn"):
    """
    Final CrIS NH3 pairing using OMPS-style temporal collocation.

    Logic:
    - Use all CrIS pixel utc_hour values.
    - Find all model time indices within +/- 1 hour of any CrIS pixel.
    - For each valid model hour:
    1. select CrIS pixels within +/- 1 hour of that model hour
    2. apply NH3 AK/prior adjustment in satellite pixel space
    3. bin paired pixels to model grid
    4. accumulate into final 2-D model grid
    """

    import numpy as np
    import xarray as xr
    import gc

    obs_swath = _standardize_cris_swath_dims_new(obs_swath)

    valid_idx = _get_valid_model_time_indices_cris(model_data, obs_swath)

    if len(valid_idx) == 0:
        raise ValueError("No model time within +/- 1 hour of CrIS UTC hour")

    model_hours_all = model_data["time_utc_hour"].values.astype(int)

    # --------------------------------------------------
    # Model grid
    # --------------------------------------------------
    lat_mod = model_data["latitude"].isel(time=0).values \
        if "time" in model_data["latitude"].dims else model_data["latitude"].values

    lon_mod = model_data["longitude"].isel(time=0).values \
        if "time" in model_data["longitude"].dims else model_data["longitude"].values

    grid_shape = lat_mod.shape

    # make model longitude convention consistent
    lon_mod_use = np.where(lon_mod < 0, lon_mod + 360, lon_mod)

    # --------------------------------------------------
    # Final accumulated 2-D grids
    # --------------------------------------------------
    grid_sum_obs = np.zeros(grid_shape, dtype=np.float32)
    grid_sum_raw = np.zeros(grid_shape, dtype=np.float32)
    grid_sum_new = np.zeros(grid_shape, dtype=np.float32)
    grid_count = np.zeros(grid_shape, dtype=np.int32)

    # --------------------------------------------------
    # Loop through all valid model times
    # --------------------------------------------------
    for it in valid_idx:

        mh = int(model_hours_all[it])
        print(f"Processing model time index {it}, UTC hour {mh}", flush=True)

        obs_sub = _select_cris_swath_for_model_hour(obs_swath, mh)

        if obs_sub is None:
            print(f"No CrIS pixels found for model UTC hour {mh}", flush=True)
            continue

        model_data_t = model_data.isel(time=it)

        # --------------------------------------------------
        # Pixel-level NH3 AK/prior adjustment
        # Keep this function unchanged
        # --------------------------------------------------
        obs_total, model_total_raw, model_total_new = (
            _compute_pixel_level_satellite_adjustment_new(
            model_data_t,
            obs_sub,
            obs_nh3_var
            )
        )

        # --------------------------------------------------
        # Spatial binning to model grid for this time window
        # --------------------------------------------------
        sat_lat = np.ravel(obs_sub["latitude"].data).astype(np.float32, copy=False)
        sat_lon = np.ravel(obs_sub["longitude"].data).astype(np.float32, copy=False)

        obs_total = np.ravel(obs_total).astype(np.float32, copy=False)
        model_total_raw = np.ravel(model_total_raw).astype(np.float32, copy=False)
        model_total_new = np.ravel(model_total_new).astype(np.float32, copy=False)

        # make satellite longitude convention consistent with model grid
        sat_lon = np.where(sat_lon < 0, sat_lon + 360, sat_lon)

        n_pix = min(
            len(sat_lat),
            len(sat_lon),
            len(obs_total),
            len(model_total_raw),
            len(model_total_new)
        )

        for k in range(n_pix):

            lat_val = sat_lat[k]
            lon_val = sat_lon[k]
            obs_val = obs_total[k]
            raw_val = model_total_raw[k]
            new_val = model_total_new[k]

            if not np.isfinite(lat_val) or not np.isfinite(lon_val):
                continue

            if not np.isfinite(obs_val):
                continue

            # nearest model grid point
            iy = np.argmin(np.abs(lat_mod[:, 0] - lat_val))
            ix = np.argmin(np.abs(lon_mod_use[0, :] - lon_val))

            grid_sum_obs[iy, ix] += obs_val

            if np.isfinite(raw_val):
                grid_sum_raw[iy, ix] += raw_val

            if np.isfinite(new_val):
                grid_sum_new[iy, ix] += new_val

            grid_count[iy, ix] += 1

        print(f"Finished accumulation for model time index {it}", flush=True)

        del obs_sub, model_data_t
        del obs_total, model_total_raw, model_total_new
        del sat_lat, sat_lon
        gc.collect()

    # --------------------------------------------------
    # Final 2-D averages
    # --------------------------------------------------
    sat_total_grid = np.full(grid_shape, np.nan, dtype=np.float32)
    model_total_raw_grid = np.full(grid_shape, np.nan, dtype=np.float32)
    model_total_new_grid = np.full(grid_shape, np.nan, dtype=np.float32)

    valid = grid_count > 0

    sat_total_grid[valid] = grid_sum_obs[valid] / grid_count[valid]
    model_total_raw_grid[valid] = grid_sum_raw[valid] / grid_count[valid]
    model_total_new_grid[valid] = grid_sum_new[valid] / grid_count[valid]

    # --------------------------------------------------
    # Final dataset
    # --------------------------------------------------
    ds_out = xr.Dataset(
        {
            f"{obs_nh3_var}_model_new": (
                ["grid_yt", "grid_xt"],
                model_total_new_grid.astype(np.float32)
            ),
            f"{obs_nh3_var}_model_raw": (
                ["grid_yt", "grid_xt"],
                model_total_raw_grid.astype(np.float32)
            ),
            f"{obs_nh3_var}_sat": (
                ["grid_yt", "grid_xt"],
                sat_total_grid.astype(np.float32)
            ),
            "n_obs": (
                ["grid_yt", "grid_xt"],
                grid_count.astype(np.float32)
            ),
        },
        coords={
            "grid_yt": model_data["grid_yt"].values,
            "grid_xt": model_data["grid_xt"].values,
            "latitude": (
                ["grid_yt", "grid_xt"],
                lat_mod.astype(np.float32)
            ),
            "longitude": (
                ["grid_yt", "grid_xt"],
                lon_mod.astype(np.float32)
            ),
        },
        attrs={
            "Units": "all NH3 columns are in mol/m2",
            "AK_correction": "model profiles are adjusted with CrIS satellite operator",
            "time_selection": "all model times within +/- 1 hour of CrIS utc_hour",
            "pairing_method": "pixel-level AK adjustment followed by satellite binning to model grid",
            "resolution": "model_grid",
            "final_dimension": "2D model grid",
        }
    )

    del grid_sum_obs, grid_sum_raw, grid_sum_new, grid_count
    del sat_total_grid, model_total_raw_grid, model_total_new_grid
    gc.collect()

    return ds_out


def cris_l2_nh3_pairing_apriori_new_1(model_data,obs_swath,model_var_liist,obs_nh3_var="nh3_totalcolumn"):
    """
    Final pairing:
    - Satellite adjusted using model vertical shape
    - Spatially averaged into model grid
    - Model column unchanged
    """

    import numpy as np
    import xarray as xr
    import gc
    # ---------------------------------------------------------
    # 1. Select model time
    # ---------------------------------------------------------

    model_data_t = _select_model_time_within_1hr(model_data, obs_swath)
    if model_data_t is None:
        raise Valueerror("No Model time within 1 hour")
    # ---------------------------------------------------------
    # 2. Pixel-level AK adjustment
    # ---------------------------------------------------------
    obs_total, model_total_raw, model_total_new = _compute_pixel_level_satellite_adjustment_new(
        model_data_t,
        obs_swath,
        obs_nh3_var
    )
    
    
    # ---------------------------------------------------------
    # 3. Spatial binning to model grid
    # ---------------------------------------------------------
    lat_mod = model_data_t.latitude.data
    lon_mod = model_data_t.longitude.data

    #sat_lat = np.asarray(obs_swath['latitude'].values).ravel()
    #sat_lon = np.asarray(obs_swath['longitude'].values).ravel()
 
    sat_lat = np.ravel(obs_swath['latitude'].data).astype(np.float32,copy=False)
    sat_lon = np.ravel(obs_swath['longitude'].data).astype(np.float32,copy=False)

    #obs_total = np.asarray(obs_total).ravel()
    #model_total_raw = np.asarray(model_total_raw).ravel()
    #model_total_new = np.asarray(model_total_new).ravel()

    obs_total = np.ravel(obs_total).astype(np.float32,copy=False)
    model_total_raw = np.ravel(model_total_raw).astype(np.float32,copy=False)
    model_total_new = np.ravel(model_total_new).astype(np.float32,copy=False)

    del obs_swath
    gc.collect()

    # make longitude convention consistent with model grid
    if np.nanmax(lon_mod) > 180:
        sat_lon = np.where(sat_lon < 0, sat_lon + 360, sat_lon)
    else:
        sat_lon = np.where(sat_lon > 180, sat_lon - 360, sat_lon)

    # initialize gridded sums/counts
    grid_sum_obs = np.zeros(lat_mod.shape, dtype=np.float32)
    grid_sum_raw = np.zeros(lat_mod.shape, dtype=np.float32)
    grid_sum_new = np.zeros(lat_mod.shape, dtype=np.float32)
    grid_count = np.zeros(lat_mod.shape, dtype=np.int32)

    n_pix = min(len(sat_lat), len(sat_lon), len(obs_total), len(model_total_raw), len(model_total_new))

    for k in range(n_pix):
        lat_val = sat_lat[k]
        lon_val = sat_lon[k]
        obs_val = obs_total[k]
        raw_val = model_total_raw[k]
        new_val = model_total_new[k]
        
    
        if not np.isfinite(lat_val) or not np.isfinite(lon_val):
            continue
        if not np.isfinite(obs_val):
            continue

        # nearest model grid point
        iy = np.argmin(np.abs(lat_mod[:, 0] - lat_val))
        ix = np.argmin(np.abs(lon_mod[0, :] - lon_val))

        grid_sum_obs[iy, ix] += obs_val

        if np.isfinite(raw_val):
            grid_sum_raw[iy, ix] += raw_val

        if np.isfinite(new_val):
            grid_sum_new[iy, ix] += new_val

        grid_count[iy, ix] += 1
    del sat_lat, sat_lon, obs_total, model_total_raw, model_total_new
    gc.collect()
    sat_total_grid = np.full(lat_mod.shape, np.nan, dtype=np.float32)
    model_total_raw_grid = np.full(lat_mod.shape, np.nan, dtype=np.float32)
    model_total_new_grid = np.full(lat_mod.shape, np.nan, dtype=np.float32)

    valid = grid_count > 0
    sat_total_grid[valid] = grid_sum_obs[valid] / grid_count[valid]
    model_total_raw_grid[valid] = grid_sum_raw[valid] / grid_count[valid]
    model_total_new_grid[valid] = grid_sum_new[valid] / grid_count[valid]
    
    del grid_sum_obs, grid_sum_raw, grid_sum_new, valid
    gc.collect()
    # ---------------------------------------------------------
    # 4. Model column (UNCHANGED)
    # ---------------------------------------------------------
    #model_column_grid = model_data_t[model_var_list[0]].astype(np.float32).data

    # ---------------------------------------------------------
    # 5. Final dataset
    # ---------------------------------------------------------
    ds_out = xr.Dataset(
        {
            f"{obs_nh3_var}_model_new": (
                ["grid_yt", "grid_xt"],
                model_total_new_grid
            ),
            f"{obs_nh3_var}_model_raw": (
                ["grid_yt", "grid_xt"],
                model_total_raw_grid
            ),
            f"{obs_nh3_var}": (
                ["grid_yt", "grid_xt"],
                sat_total_grid
            ),
        },
        coords={
            "grid_yt": model_data_t.grid_yt,
            "grid_xt": model_data_t.grid_xt,
            "latitude": (["grid_yt", "grid_xt"], model_data_t.latitude.astype(np.float32).data),
            "longitude": (["grid_yt", "grid_xt"], model_data_t.longitude.astype(np.float32).data),
        },
        attrs={
            "Units": "all are in mol/m2",
            "AK_correction": "model profiles are adjusted with atellite operator",
            "resolution": "model_grid",
        }
    )
    del model_data_t
    return ds_out
