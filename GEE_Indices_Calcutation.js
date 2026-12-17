// =========================================================================
// 1. STUDY AREA
// =========================================================================
var aoi = ee.FeatureCollection('projects/myapp-489907/assets/kbd');

Map.centerObject(aoi, 12);
Map.addLayer(aoi, {color: 'red'}, 'KBD Study Area Boundary');

// =========================================================================
// 2. CLOUD MASKING & SCALING FUNCTION (SENTINEL-2 SR)
// =========================================================================
function maskAndScaleS2(image) {
  var scl = image.select('SCL');
  // Mask out saturated/defective (1), dark/shadows (2, 3), clouds (8, 9, 10), snow (11)
  var mask = scl.neq(1).and(scl.neq(2)).and(scl.neq(3))
                .and(scl.neq(8)).and(scl.neq(9)).and(scl.neq(10)).and(scl.neq(11));
  
  return image.updateMask(mask)
              .divide(10000)
              .copyProperties(image, ['system:time_start']);
}

// =========================================================================
// 3. FILTER COLLECTION FOR FEBRUARY 2025
// =========================================================================
var s2Feb2025 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
  .filterBounds(aoi)
  .filterDate('2025-02-01', '2025-03-01') // Covers all of February 2025
  .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 30))
  .map(maskAndScaleS2);

print('Number of February 2025 scenes found for KBD:', s2Feb2025.size());

// Create a cloud-free median composite clipped to Estate shapefile
var composite = s2Feb2025.median().clip(aoi);

// =========================================================================
// 4. CALCULATE RENDVI, CIRE, NDMI, AND DSI SEPARATELY
// =========================================================================
// RENDVI = (B8 - B5) / (B8 + B5)
var rendvi = composite.normalizedDifference(['B8', 'B5']).rename('RENDVI');

// CIRE = (B8 / B5) - 1
var cire = composite.expression('(NIR / RE1) - 1', {
  'NIR': composite.select('B8'),
  'RE1': composite.select('B5')
}).rename('CIRE');

// NDMI = (B8 - B11) / (B8 + B11)
var ndmi = composite.normalizedDifference(['B8', 'B11']).rename('NDMI');

// DSI (Drought Stress Index) = B11 / B8
var dsi = composite.expression('SWIR1 / NIR', {
  'SWIR1': composite.select('B11'),
  'NIR': composite.select('B8')
}).rename('DSI');

// =========================================================================
// 5. VISUALIZE ON THE MAP
// =========================================================================
var vegPalette = ['d7191c', 'fdae61', 'ffffbf', 'a6d96a', '1a9641']; // Red to Green
var moisturePalette = ['8c510a', 'd8b365', 'f6e8c3', '5ab4ac', '01665e']; // Brown (Dry) to Teal (Wet)
var droughtPalette = ['1a9641', 'a6d96a', 'ffffbf', 'fdae61', 'd7191c']; // Green (Low Stress) to Red (High Stress)

Map.addLayer(composite, {bands: ['B4', 'B3', 'B2'], min: 0, max: 0.3}, 'True Color (Feb 2025)', false);
Map.addLayer(rendvi, {min: 0, max: 0.8, palette: vegPalette}, 'RENDVI (Feb 2025)');
Map.addLayer(cire, {min: 0, max: 4.0, palette: vegPalette}, 'CIRE (Feb 2025)', false);
Map.addLayer(ndmi, {min: -0.4, max: 0.6, palette: moisturePalette}, 'NDMI (Feb 2025)', false);
Map.addLayer(dsi, {min: 0.3, max: 1.8, palette: droughtPalette}, 'DSI (Feb 2025)', false);

// =========================================================================
// 6. COMPUTE MEAN STATISTICS FOR Estate SHAPEFILE
// =========================================================================
var allIndices = rendvi.addBands([cire, ndmi, dsi]);
var stats = allIndices.reduceRegion({
  reducer: ee.Reducer.mean(),
  geometry: aoi.geometry(),
  scale: 10,
  maxPixels: 1e13
});

print('KBD Mean Index Values (February 2025):', stats);

// =========================================================================
// 7. EXPORT 4 SEPARATE GEO-TIFF MAPS TO GOOGLE DRIVE
// =========================================================================
var exportFolder = 'GEE_Exports_KBD_Feb2025';
var regionGeom = aoi.geometry();

// 1. Export RENDVI
Export.image.toDrive({
  image: rendvi.toFloat(),
  description: 'KBD_RENDVI_Feb2025',
  folder: exportFolder,
  fileNamePrefix: 'KBD_RENDVI_Feb2025',
  region: regionGeom,
  scale: 10,
  crs: 'EPSG:4326',
  maxPixels: 1e13
});

// 2. Export CIRE
Export.image.toDrive({
  image: cire.toFloat(),
  description: 'KBD_CIRE_Feb2025',
  folder: exportFolder,
  fileNamePrefix: 'KBD_CIRE_Feb2025',
  region: regionGeom,
  scale: 10,
  crs: 'EPSG:4326',
  maxPixels: 1e13
});

// 3. Export NDMI
Export.image.toDrive({
  image: ndmi.toFloat(),
  description: 'KBD_NDMI_Feb2025',
  folder: exportFolder,
  fileNamePrefix: 'KBD_NDMI_Feb2025',
  region: regionGeom,
  scale: 10,
  crs: 'EPSG:4326',
  maxPixels: 1e13
});

// 4. Export DSI
Export.image.toDrive({
  image: dsi.toFloat(),
  description: 'KBD_DSI_Feb2025',
  folder: exportFolder,
  fileNamePrefix: 'KBD_DSI_Feb2025',
  region: regionGeom,
  scale: 10,
  crs: 'EPSG:4326',
  maxPixels: 1e13
});