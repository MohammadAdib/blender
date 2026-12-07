Blender Mo Edition
==================

A fork of [Blender](https://www.blender.org) 5.3, tuned for designing 3D printed parts.
Builds for Windows, macOS and Linux: [latest release](https://github.com/MohammadAdib/blender/releases/tag/mo-edition).

Changes from Blender
--------------------

### Booleans

- Boolean modifiers are computed in the background: Blender stays responsive and the new
  geometry appears when it is ready. The 3D Viewport header shows the progress.
- Update modes in the 3D Viewport header: **Background** (default), **Manual** (update with
  **Recalculate**, `Ctrl+Shift+B`) and **Live** (computed immediately, like Blender).
- Booleans don't update while in Edit Mode, only after leaving it.
- Results are cached, so booleans whose inputs didn't change are never recomputed.
- Exporting, applying and converting wait for outdated booleans, so they always use up to date
  geometry.

### Modifiers

- **Fillet** modifier: adds a rounded (rolling ball) fillet where the object meets a target
  object, as part of the object's mesh, so it can be joined to the target with a Boolean union
  (use the Manifold solver). Radius and resolution can be changed. The target's mesh is used
  without its modifiers.
- Mirror modifier **Global** option: mirror across the world origin, regardless of the object's
  origin or a mirror object. On by default for new Mirror modifiers.
- Objects displayed as **Bounds** show a box for every mirrored copy (following the mirror
  object's rotation), instead of one box around all of them.

### Import & Export

- **STEP/IGES import** (File > Import, or drag and drop): converts CAD files to meshes with an
  adjustable resolution and shows the triangle count. Meshes are watertight with outward normals
  and flat shading. Runs in the background with progress in the 3D Viewport header. Uses gmsh,
  which is downloaded the first time (about 42 MB).
- STL export:
  - Uses the viewport's evaluated geometry, so objects with many booleans export quickly.
    Properties default to Viewport.
  - **Selection Only** is on when objects are selected.
  - **Ignore Mirror** (on by default): apply all modifiers except Mirror.
  - **Increment File Names**: exporting `fuse0.stl` with several objects selected also writes
    `fuse1.stl`, `fuse2.stl`, ... in the order the objects were selected.
  - **Rename Objects** (on by default): exported objects are renamed after their file.
  - **Export as STL...** in the object's right-click menu: the same export, named after the active
    object, with Selection Only always on.
- **File > Export > Replace All STLs**: choose a folder, every STL file in it and its subfolders
  whose name matches an object is exported again from that object. **Selection Only** (on by
  default) limits this to the selected objects.

### Objects

- **Add (Shift+A) > STL**: a list of often used STL files (such as Boolean cutters) that can be
  added at the 3D cursor. Files are added with **Add STL** and the list is kept between sessions.
- **Object > Replace with STL** (also in the right-click menu): replaces the object's geometry
  with an STL file, keeping its transform, materials and modifiers.
- Cylinder **Bolt Pattern** option: adds 4 cylinders on a square with the given spacing, as one
  mesh.
- **Copy** (`Ctrl+C`) copies only the selected objects. References to other objects (Boolean
  cutters, mirror objects, parents, ...) are cleared instead of copying those objects too.
  Collection instances keep their collection.

### Interface

- Tapping `,` in the 3D Viewport switches the transform orientation between Global and Local,
  holding `,` and moving the mouse opens the orientation pie menu.
- Named "Blender Mo Edition" (window title, splash screen, installers).

### Builds

- Every push to `main` updates a single GitHub release with a Windows installer and portable zip,
  a macOS (Apple Silicon) disk image and a Linux archive. The version number follows Blender.

Blender
-------

Everything else is Blender. See the [Blender website](https://www.blender.org), the
[manual](https://docs.blender.org/manual/en/latest/index.html) and the
[build instructions](https://developer.blender.org/docs/handbook/building_blender/).
