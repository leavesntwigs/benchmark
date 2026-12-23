#!/usr/bin/env python
# coding: utf-8

import xarray as xr
import xradar as xd
import numpy as np

def calculate_speed_orientation(u_avg, v_avg):
    orientation = np.rad2deg(np.arctan2(u_avg, v_avg)) % 360
    speed = np.sqrt(u_avg**2 + v_avg**2)
    return speed, orientation


filename = "RadxVolumeCanonicalSin.nc"

# RadxEvad

# use preset parameter file instead of 
# generate a default parameter file
#RadxEvad_command = f"/Users/brenda/lrose/bin/RadxEvad --print_params >! RadxEvad.params"
#get_ipython().system(RadxEvad_command)

# edit the RadxEvad parameter file -- THIS WILL OVERWRITE THE PARAMETER FILE
# sed_command = f"sed -i 's|output_netcdf_dir =.*|output_netcdf_dir = \"./netcdf\";|' RadxEvad.params"
# get_ipython().system(sed_command)
# get_ipython().system('sed -i \'s/output_netcdf_dir =.*/output_netcdf_dir = \\".\\/netcdf\\";/\' RadxEvad.params')


#!sed -i 's/output_netcdf_dir =.*/output_netcdf_dir = \".\/netcdf\";/' RadxEvad.params
# get_ipython().system("sed -i 's/profile_min_height =.*/profile_min_height = 0.1;/' RadxEvad.params")
# get_ipython().system("sed -i 's/profile_max_height =.*/profile_max_height = 5;/' RadxEvad.params")
# get_ipython().system("sed -i 's/profile_height_interval =.*/profile_height_interval = 0.1;/' RadxEvad.params")
# s/range_gate_geom_equal =.*/range_gate_geom_equal = TRUE;/;


# In[20]:

RadxEvad_command = f"/Users/brenda/lrose/bin/RadxEvad -f {filename}  -params RadxEvad.params"
get_ipython().system(RadxEvad_command)
# get_ipython().system('RadxEvad -f filename  -params RadxEvad.params')



radx_evad = xr.open_dataset("netcdf_RadxEvad_sin/19700101/profile.19700101_000000.unknown.nc")


# calculate wind speed and direction, store in pandas dataframe?
radx_speed, radx_direction = calculate_speed_orientation(radx_evad.u, radx_evad.v)


## In[24]:
#
#
#radx_speed
#
#
## In[25]:
#
#
#radx_direction
#
#
## In[ ]:
#
#
## the following is for RadxEvad interop
#
#
## In[4]:
#
# div_dt = xd.io.open_cfradial1_datatree(filename) # deprecated
div_dt = xd.open_datatree(filename, engine="cfradial1")

nsweeps = div_dt.dims['sweep']

azs = div_dt['/sweep_0'].azimuth.data
print("nsweeps: ", nsweeps)
print("azs: ", azs)


## In[5]:


sweep0 = div_dt['/sweep_0']


## In[13]:


sweep0.elevation.data[0]


## In[21]:


nGates = sweep0.dims['range']
startRangeKm = sweep0.range.data[0] / 1000.0
gateSpacingKm = (sweep0.range.data[1] - sweep0.range.data[0]) / 1000.0
print("gateSpacingKm = ", gateSpacingKm)

radarLatitudeDeg = np.float64(div_dt.latitude)
radarLongitudeDeg = np.float64(div_dt.longitude)
radarAltitude = np.float64(div_dt.altitude)
nyquist = 25.0  # THIS CANNOT BE ZERO!
#
nrays = sweep0.dims['azimuth']    #  nrays is number of rays per sweep
print("nrays = ", nrays)

isweep = 0
sweep_index = np.empty([nsweeps])
a = np.empty((nsweeps*nrays,nGates), dtype=np.float32)          # velocity data: [all_rays, nGates] =  [nsweeps*nrays, nGates]
## a = np.empty([nrays,nGates])          # velocity data: [all_rays, nGates] =  [nsweeps*nrays, nGates]
nAz = azs.size
#
print("rays shape = ", a.shape)
## elevs = np.empty ?? or c_float ?? (nsweeps * c_float)  HERE!!!! need to define elevs somehow !!!!
elevs = np.ones(1, dtype=np.float32)   # TODO fix this magic number 1 for number of sweeps
elevs[0] = sweep0.elevation.data[0]

sweep_index[0] = nAz-1; # zero index array

for group in div_dt.match("/sweep_*"):
    print(f"Node Name: {group}")
    print(f"filling a[{isweep*nAz} : {isweep*nAz+nAz},:]")
    a[isweep*nAz:isweep*nAz+nAz,:] = div_dt[group]["VEL"].data
    if (isweep > 0):
        sweep_index[isweep] = sweep_index[isweep-1] +  nAz  # div_dt[group].azimuth.size
    elevs[isweep] = div_dt[group]["elevation"][0].item()
    isweep += 1

# substitute missing value for nans
rays = np.nan_to_num(a, copy=False, nan=-9999.0)

# make the same as PyArt ...
# zlevels = np.arange(100, 5000, 100)  # height above radar
profile_max_height = 5
profile_min_height = 0.1
profile_height_interval = 0.1

slice_delta_azimuth = 10   # this should be the difference in azimuths; match value in params file
min_vel_values_per_slice = 1
max_to_from_direction_error = 45  # 45 is the default; I was using 120 for the ones canonical test

nZ = (int) ((profile_max_height - profile_min_height) / profile_height_interval) # ???  + 1


#  uu,vv are calculated for each elevation and one elevation per sweep
ht = np.zeros(nZ, dtype=np.float32) # initialize to all zeros
uu = np.zeros(nZ, dtype=np.float32) # initialize to all zeros
vv = np.zeros(nZ, dtype=np.float32) # initialize to all zeros
ww = np.zeros(nZ, dtype=np.float32) # initialize to all zeros
div = np.zeros(nZ, dtype=np.float32) # initialize to all zeros

from ctypes import *
import ctypes
import numpy as np

# create a pointer type ...
c_float_p = ctypes.POINTER(ctypes.c_float)
c_size_t_p = ctypes.POINTER(ctypes.c_size_t)

# make sure the in and out arrays are of the correct type ...
# x = x.astype(np.float32)
# y = y.astype(np.float32)
sweep_index = sweep_index.astype(np.uintp)

# load the library ...
# cdll.LoadLibrary("liblroselite.so")
# lroselite = CDLL("liblroselite.so")

cdll.LoadLibrary("/Users/brenda/git/lrose-lite/RadxEvadF/lroselite.dylib")
lroselite = CDLL("lroselite.dylib")

lroselite.RadxEvad

#"""
#void RadxEvad (
#     const size_t *sweep_index,  // array of starting ray number for each sweep
#     const size_t nsweeps,
#     const float *rays, 
#     const size_t nrays, // rays per sweep
#     const float *elevs, // elevation for each sweep
#     const float *azs,   // azimuth for each ray; same dimension and length as rays
#     size_t  nGates,
#     float startRangeKm,
#     float gateSpacingKm,
#     float radarLatitudeDeg,
#     float radarLongitudeDeg,
#     float _radarAltitude, 
#     float nyquist,
#     float *ht, 
#     float *uu, 
#     float *vv, 
#     float *ww, 
#     float *div,
#     float profile_max_height,
#     float profile_min_height,
#     float profile_height_interval
#    );
#
#    """

# call the C++ library ...
lroselite.RadxEvad(sweep_index.ctypes.data_as(c_size_t_p),  
    c_size_t(nsweeps),
    rays.ctypes.data_as(c_float_p), 
    c_size_t(nrays),
    elevs.ctypes.data_as(c_float_p), 
    azs.ctypes.data_as(c_float_p), 
    c_size_t(nGates),
    c_float(startRangeKm),
    c_float(gateSpacingKm),
    c_float(radarLatitudeDeg),
    c_float(radarLongitudeDeg),
    c_float(radarAltitude),
    c_float(nyquist),
    ht.ctypes.data_as(c_float_p),
    uu.ctypes.data_as(c_float_p),
    vv.ctypes.data_as(c_float_p),
    ww.ctypes.data_as(c_float_p),
    div.ctypes.data_as(c_float_p),
    c_float(profile_max_height),
    c_float(profile_min_height),
    c_float(profile_height_interval),
    c_float(slice_delta_azimuth),
    c_int(min_vel_values_per_slice),
    c_float(max_to_from_direction_error)
    )

print("radxevad-lite uu: ", uu)
# replace missing values with nan
uu[uu<-999] = np.nan
vv[vv<-999] = np.nan
# A[A==NDV]=numpy.nan
print("uu fixed up ", uu)
print("vv fixed up ", vv)
radxf_speed, radxf_direction = calculate_speed_orientation(uu, vv)

#
#
## In[ ]:
#
#
### call the C++ library ...  something like this; see ERAD2026 notebook for an example
##lroselite.RadxEvad(sweep_index.ctypes.data_as(c_size_t_p),  
##    c_size_t(nsweeps),
##    rays.ctypes.data_as(c_float_p), 
##    c_size_t(nrays),
##    elevs.ctypes.data_as(c_float_p), 
##    azs.ctypes.data_as(c_float_p), 
##    c_size_t(nGates),
##    c_float(startRangeKm),
##    c_float(gateSpacingKm),
##    c_float(radarLatitudeDeg),
##    c_float(radarLongitudeDeg),
##    c_float(radarAltitude),
##    c_float(nyquist),
##    ht.ctypes.data_as(c_float_p),
##    uu.ctypes.data_as(c_float_p),
##    vv.ctypes.data_as(c_float_p),
##    ww.ctypes.data_as(c_float_p),
##    div.ctypes.data_as(c_float_p),
##    )
#
#
# In[1]:


"""
=========================================
Calculate and Plot VAD profile
=========================================

Calculates a VAD and plots a vertical profile of wind
"""

# Author: Daniel Wolfensberger (daniel.wolfensberger@meteoswiss.ch)
# License: BSD 3 clause

import matplotlib.pyplot as plt
#import numpy as np
# from open_radar_data import DATASETS

import pyart

# Read in a sample file
#filename = DATASETS.fetch("MLA2119412050U.nc")
# filename = "data/RadxVolumeDeNovo.nc"
radar = pyart.io.read_cfradial(filename)

# Loop on all sweeps and compute VAD
zlevels = np.arange(100, 5000, 100)  # height above radar
u_allsweeps = []
v_allsweeps = []

for idx in range(radar.nsweeps):
    radar_1sweep = radar.extract_sweeps([idx])
    vad = pyart.retrieve.vad_browning(
        # radar_1sweep, "corrected_velocity", z_want=zlevels
        radar_1sweep, "VEL", z_want=zlevels
    )
    u_allsweeps.append(vad.u_wind)
    v_allsweeps.append(vad.v_wind)

# Average U and V over all sweeps and compute magnitude and angle
u_avg = np.nanmean(np.array(u_allsweeps), axis=0)
v_avg = np.nanmean(np.array(v_allsweeps), axis=0)

print("u_avg:", u_avg)
print("v_avg:", v_avg)

orientation = np.rad2deg(np.arctan2(-u_avg, -v_avg)) % 360
# BEJ orientation = np.rad2deg(np.arctan2(u_avg, v_avg)) % 360
speed = np.sqrt(u_avg**2 + v_avg**2)

print("pyart speed: ", speed)
print("radxevad   : ", radx_speed)
print("radxevad lt: ", radxf_speed)

radx_eval_alt_levels = (radx_evad.z + radx_evad.alt.data) * 1000
pyart_alt_levels = zlevels + radar.altitude["data"][0]
print("pyart.altitude.. ", pyart_alt_levels)
print("radx_eval.alt..  ", type(radx_evad.alt))
print("radx_eval.alt..  ", radx_eval_alt_levels.values)

# Display vertical profile of wind
fig, ax = plt.subplots(1, 2, sharey=True)
ax[0].plot(speed,  pyart_alt_levels, linewidth=2, label="PyArt")
# ax[0].plot(speed,  zlevels + radar.altitude["data"][0], linewidth=2)
ax[0].plot(radx_speed, radx_eval_alt_levels.values, marker="o", label="RadxEvad")
ax[0].plot(radxf_speed, zlevels, marker="x", label="RadxEvad lite")  
ax[1].plot(orientation,    pyart_alt_levels, linewidth=2)
ax[1].plot(radx_direction, radx_eval_alt_levels.values, marker="o")
ax[1].plot(radxf_direction, zlevels, marker="x")
ax[0].set_xlabel("Wind speed [m/s]")
ax[1].set_xlabel("Wind direction [deg]")
ax[0].set_ylabel("Altitude [m]")
ax[0].legend()
fig.suptitle("Wind profile obtained from VAD")
fig.savefig('pyart_vad_canonical_divergent.png')




# --------- delete from here down? -------
#
## In[3]:
#
#
#import xradar as xd
#
#
## In[4]:
#
#
#dt = xd.io.open_cfradial1_datatree(filename)
#dt
#
#
## In[7]:
#
#
#dt['/sweep_0']
#
#
## In[5]:
#
#
## set the in and out arrays ...
## Instead of appending rows, allocate a suitably sized array, and then assign to it row-by-row:
#
#nsweeps = div_dt.dims['sweep']
#
#azs = div_dt['/sweep_0'].azimuth.data
#
#nGates = div_dt['/sweep_0'].dims['range']
#startRangeKm = div_dt['/sweep_0'].range.data[0]
#gateSpacingKm = div_dt['/sweep_0'].range.data[1] - div_dt['/sweep_0'].range.data[0]
#radarLatitudeDeg = np.float64(div_dt['/sweep_0'].latitude)
#radarLongitudeDeg = np.float64(div_dt['/sweep_0'].longitude)
#radarAltitude = np.float64(div_dt['/sweep_0'].altitude)
#nyquist = 0.0
#
#nrays = div_dt['/sweep_0'].dims['azimuth']    #  nrays is number of rays per sweep
#print("nrays = ", nrays)
#
#isweep = 0
#sweep_index = np.empty([nsweeps])
#a = np.empty((nsweeps*nrays,nGates), dtype=np.float32)          # velocity data: [all_rays, nGates] =  [nsweeps*nrays, nGates]
## a = np.empty([nrays,nGates])          # velocity data: [all_rays, nGates] =  [nsweeps*nrays, nGates]
#nAz = azs.size
#
#print("rays shape = ", a.shape)
## elevs = np.empty ?? or c_float ?? (nsweeps * c_float)  HERE!!!! need to define elevs somehow !!!!
#elevs = np.ones(4, dtype=np.float32)   # TODO fix this
#elevs[0] = 10.0
#elevs[1] = 20.0
#elevs[2] = 40.0
#elevs[3] = 80.0
#
#for group in div_dt.match("/sweep_*"):
#    # WORKING HERE ... do I need to_dataset?
#    # sweep0ds = div_dt['/sweep_0'].to_dataset()
#    print(f"Node Name: {group}")
#    # a[isweep*nrays:isweep*nrays+nrays] = div_dt[group]["VEL"].data
#    print(f"filling a[{isweep*nAz} : {isweep*nAz+nAz},:]")
#    a[isweep*nAz:isweep*nAz+nAz,:] = div_dt[group]["VEL"].data
#    # mya[isweep*nrays:isweep*nrays+nrays,:]  HERE!!
#    if (isweep > 0):
#        sweep_index[isweep] = sweep_index[isweep-1] +  nAz  # div_dt[group].azimuth.size
#    elevs[isweep] = div_dt[group]["elevation"][0].item()
#    # div_dt[group].elevation??  # not currently working
#    isweep += 1
#
## really, rays is better named velocity, because it is the velocity data for all sweeps, for all azimuths/rays, for all gates/ranges
## rays = a  # need a flat structure of all the rays for all the sweeps for all the ranges/gates
#
## subsitute missing value for nans
#rays = np.nan_to_num(a, copy=False, nan=-9999.0)
#
## use default for these ...
#profile_max_height = 20.0
#profile_min_height = 0.5
#profile_height_interval = 0.5
#
#nZ = (int) ((profile_max_height - profile_min_height) / profile_height_interval) + 1
#
#
##  uu,vv are calculated for each elevation and one elevation per sweep
#ht = np.zeros(nZ, dtype=np.float32) # initialize to all zeros
#uu = np.zeros(nZ, dtype=np.float32) # initialize to all zeros
#vv = np.zeros(nZ, dtype=np.float32) # initialize to all zeros
#ww = np.zeros(nZ, dtype=np.float32) # initialize to all zeros
#div = np.zeros(nZ, dtype=np.float32) # initialize to all zeros
#
## create a pointer type ...
#c_float_p = ctypes.POINTER(ctypes.c_float)
#c_size_t_p = ctypes.POINTER(ctypes.c_size_t)
#
## make sure the in and out arrays are of the correct type ...
## x = x.astype(np.float32)
## y = y.astype(np.float32)
#sweep_index = sweep_index.astype(np.uintp)
#
#
## In[ ]:
#
#
#
#
