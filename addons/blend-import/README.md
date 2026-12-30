# Blender import

Lumit uses this to open `.blend` files, and to read the cameras and lights in them, on a
computer with no Blender of its own. It is a copy of Blender, unchanged, which Lumit runs
in the background. A copy already on the computer is used first.

Each file is the one published on Blender's own download site, fetched from there and
checked against the SHA-256 listed beside it.

| Computer | Version | Download | Installed |
| --- | --- | --- | --- |
| Windows | 5.2.6 | 406 MB | 945 MB |
| Mac with Apple silicon | 5.2.6 | 346 MB | 935 MB |
| Mac with Intel | 4.5.18 | 340 MB | 914 MB |
| Linux | 5.2.6 | 384 MB | 1.24 GB |

4.5 is the last version made for Intel Macs. A file saved by a newer version opens there
without the parts 4.5 does not know.

## Licence

Blender is free software under the GNU General Public License, version 3 or later. The
licence is inside every download and at
[blender.org/about/license](https://www.blender.org/about/license/), and the source code is
at [projects.blender.org](https://projects.blender.org/blender/blender).

Lumit is not connected with the Blender Foundation or endorsed by it.
