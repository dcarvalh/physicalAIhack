# Collector design

The operator selects the brick and the plate by color. Planner collection ends at presentation by default. A full transfer gives two training episodes. The arm keeps its grasp between episodes. The inspection camera can be either D415. Its role does not change the recorded streams.

```mermaid
flowchart LR
  Leader[SO-101 leader] --> Real[Physical follower]
  Leader --> Sim[Workshop SO-101 in Isaac Sim 6.2]
  Light[Indoor sky dome, overhead lamps, and window sunlight] --> Sim
  Truth[Simulator object poses] --> Plan[Waypoint planner and IK]
  Plan --> Sim
  Real --> R[Frame recorder]
  Sim -->|tiled RGB| R
  R --> H[Complete local demonstration]
  H --> E[LeRobot export]
  E --> Pick[Pick dataset]
  E --> Place[Place dataset]
```

```mermaid
stateDiagram-v2
  [*] --> Pick
  Pick --> Hold: Brick reaches inspection point
  Hold --> Saved: Successful pick-only presentation
  Hold --> Place: Full transfer requested
  Place --> Saved: Brick rests on selected plate
  Pick --> Discarded: Cancel or failed grasp
  Place --> Discarded: Cancel or failed placement
```

## Implementation and test plan

1. Build the station with the workshop arm and the supplied USD color variants. Sample brick and plate poses, light settings, and the wrist mount from a seed. Check units, colors, and camera heights.
2. Record pre-action images and joints with their action. Keep RGB for all cameras. Keep D415 depth for physical recordings. Check the episode split and export.
3. Connect the leader and planner to the same recorder. Test teleop controls with simulated inputs. Test the planner with contact physics, one environment, and small images.
