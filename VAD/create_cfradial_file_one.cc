#include <limits.h>
#include <cmath>
#include "Radx/RadxVol.hh"
#include "Radx/RadxRay.hh"
#include "Radx/RadxField.hh"
#include "Radx/RadxSweep.hh"
#include "Radx/RadxFile.hh"

#define INTERVAL 10
//      360 / INTERVAL
#define NAZIMUTH 36   

// take an existing field in a volume, copy it,
// rename it, then insert new data values
void createRadxVolumeOneDirection() {
 

  int nSweeps = 1;
  int nRays = NAZIMUTH;
  // int nFields = 2;
  int nGates = 2;


  if (nGates * nRays > 100) {
    printf("error: nGates * nRays > 100\n");
    exit(1); 
  }
  Radx::fl32 rawData[100];

  // set all values to zero
  for (int r=0; r<nRays; r++) {
    float iaz = r * 10; // (i % 36) * 10;
    float value = 0.0;
    int idx = r*nGates;
    rawData[idx] = value;
    rawData[idx+1] = value;
    printf("iaz = %f, sin(iaz) = %f\n", iaz, rawData[idx]);
  }

  // for 90 and 270 degrees, set values to 1 and -1, respectively
  int r = 9;
  float iaz = r * 10; 
  int idx = r*nGates;
  rawData[idx] = 1.0;
  rawData[idx+1] = 1.0;
  printf("iaz = %f,  = %f\n", iaz, rawData[idx]);

  r = 27;
  iaz = r * 10; 
  idx = r*nGates;
  rawData[idx] = -1.0;
  rawData[idx+1] = -1.0;
  printf("iaz = %f,  = %f\n", iaz, rawData[idx]);
  
  Radx::si16 newData[100];

  for (int i=0; i<100; i++) {
    newData[i] = i * -1;
  }

  RadxVol *radxVol = new RadxVol();
  radxVol->setLatitudeDeg(30);
  radxVol->setLongitudeDeg(-89);
  radxVol->setAltitudeKm(0.0);  // (0.054);
 
  // So, is the ray the base element? (YES) i.e. create rays first,
  // then add fields (filled with data)  to the rays
  // associate the ray with a sweep number?
  // then add the ray to the volume?
  // finally move the data from the fields to a giant memory
  // space managed by the volume, with rays, sweeps, and fields
  // pointing to sections in the giant memory space?

  // for each sweep 
  for (int s=0; s<nSweeps; s++) {
    // for each ray of data
    for (int r=0; r<nRays; r++) {
      RadxRay *newRay = new RadxRay();

      newRay->setVolumeNumber(1);
      newRay->setSweepNumber(s);
      newRay->setRayNumber(r);
      newRay->setAzimuthDeg(r*INTERVAL);
      newRay->setElevationDeg(0.0); // (s+1)*20);
        
      //const string units = "m/s"; 
      Radx::fl32 missingValue = -999;
      //      const Radx::si16 *data = &rawData[0];
      double scale = 1.0;
      double offset = 0.0;
      bool isLocal = false;
      bool isQualifier = false;

      int idx;
      idx = s*(nRays*nGates) + r*nGates; 

//RadxField* RadxRay::addField(const string &name,
//                             const string &units,
//                             size_t nGates,
//                             Radx::fl32 missingValue,
//                             const Radx::fl32 *data,
//                             bool isLocal,
//                             bool isQualifier)


      RadxField *field1 = newRay->addField("VEL", "m/s", nGates, missingValue, &rawData[idx], isLocal, isQualifier);
      // RadxField *field1 = newRay->addField("VEL", "m/s", nGates, missingValue, &rawData[idx], scale, offset, isLocal);
      //idx += 50;
      //RadxField *field2 = newRay->addField("DBZ", "dB", nGates, missingValue, &rawData[idx], scale, offset, isLocal);

      // to avoid this warning ...
      // WARNING - Range geom has not been set on ray
      double startRangeKm = 3.0;
      double gateSpacingKm = 5.0;
      newRay->setRangeGeom(startRangeKm, gateSpacingKm);

      radxVol->addRay(newRay);
    }
    // RadxSweep *sweep = radxVol->getSweepByNumber(s);
    // sweep->setFixedAngleDeg((s+1)*20);  // RadxEvad needs the elevation angle for the sweep
  }

  radxVol->loadFieldsFromRays(); // moves data from ray fields to volumes  
  radxVol->loadSweepInfoFromRays(); // needed for RadxEvad elev of sweep 
  RadxSweep *sweep = radxVol->getSweepByNumber(0);
  sweep->setFixedAngleDeg(1.0); // 20);  // RadxEvad needs the elevation angle for the sweep
  radxVol->printWithFieldData(cout); 

  RadxFile outFile;
  // outFile.writeToPath(*radxVol, "/Users/brenda/git/lrose-test/libs/Radx/createRadxVolumeDeNovo.nc");
  outFile.writeToPath(*radxVol, "RadxVolumeCanonicalOne.nc");

}


int main (int argc, char* argv[]) {

  createRadxVolumeOneDirection();

}
