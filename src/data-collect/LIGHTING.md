# Set the station lighting

The default scene uses a plain white dome, two parallel ceiling strips and a distant window. The strips provide uniform light over the table. The window adds weak, diffuse daylight.

## Change a setting

An empty panorama list selects the white dome. To use your own indoor office panorama, put the EXR file in `src/data-collect/assets/hdri/` and add its file name under `[dome]`. Keep the same EXR files when you replay an episode. [Default settings](lighting.toml) · [HDRI directory](assets/hdri/)

Pass a TOML file with `--lighting PATH`. Include only the settings you want to change. For each numeric setting that has a range in the default file, use a single number to fix the value or a pair to set the uniform sampling range. For example, save this file as `workshop.toml` in the collector directory.

```toml
[dome]
files = ["university_workshop_1k.exr"]
intensity = 260
yaw_deg = 90

[lamps]
intensity = [500, 900]
temperature_k = 4200

[sun]
intensity = 0
```

This example turns off direct sunlight. To light the table through the window, set a positive sun intensity. Adjust `[window].patch_x_m` and `patch_y_m` to move the light patch relative to the arm base. Distances use metres. Sun elevation is the angle above the table in degrees.

```bash
/isaac-sim/python.sh collect.py planner --seed 12 --lighting workshop.toml --output /captures/workshop
```

## Repeat a sample

Use the same batch seed, station index and configuration to repeat the lighting. The global seed controls the panorama, dome rotation and sunlight. The station seed equals the batch seed plus the station index. It controls the lamps and the window dimensions and position.

The raw episode metadata contains the settings under `station.lighting`. The `global` entry contains the selected EXR name, dome intensity and yaw, sun direction, angular diameter, intensity and color temperature. The `station` entry contains the lamp settings, station origin and window dimensions. Lamp, window and light-patch positions use station coordinates.

## Local camera check

These frames show the yellow brick at inspection. Both runs use the same studio dome, ceiling lamps, window, and joint targets. The top row includes direct sunlight. The bottom row uses zero sun intensity. The depth previews show larger distances in lighter gray. The raw files keep depth in metres.

![Three RGB views and two depth views at inspection, with sunlight on and off](camera-views.jpg)
