# Lumit addons

The catalogue of official addons for [Lumit](https://lumitlab.com).

An addon is a large optional download Lumit never ships and never fetches on its own.
The model runtime is shared. Each model pack has a licence and a manifest describing
its files and task. A program is a whole application Lumit runs in the background, such
as the one that opens `.blend` files. Lumit works without any addons.

Every model here analyses media on your own machine using the CPU or GPU.
There is no account, no server and nothing metered. A model here produces
a depth map, a matte, an in-between frame, the shape of the thing you clicked on, the
words spoken, their timing and speaker, or voices separated from noise or other speakers.
The catalogue excludes generative models and services that need an API key.

## How the app reads this

Press Check for addons on the Addons page in Settings and Lumit fetches `index.json`
from this repository's main branch. Nothing is fetched at start-up and nothing is probed
on a timer, so that button is the only time the app looks.

`index.json` is built from the folders under `addons/`. Each folder holds its
`addon.json` manifest and a README naming where the file comes from, its licence, and
the tensors Lumit speaks to it with. An install copies the manifest into the addon
folder unchanged.

Weights are fetched from their upstream release pages, checked against the SHA-256 in
the manifest before Lumit sees them. A file upstream may replace is kept on this
repository's releases instead, which changes the url and nothing else.

## Proposing an addon

Open a pull request adding a folder under `addons/`, then run the check.

```
python scripts/build_index.py
python scripts/check.py
```

The first writes `index.json`, which is never edited by hand. The second reads every
manifest and makes sure the index matches the folders, and it runs on every push and
pull request. Pass `--fetch` to download each file and check its size and hash as well,
which takes a while, and `--only <id>` to narrow that to one addon.

What gets in is an analysis model doing a supported task, under a licence anyone
can read. Anything generative is refused. A pack under a non-commercial licence sets
`"non_commercial": true` and `"format": 2`. Lumit asks before installing it, and builds
too old to ask leave it out of the list.

A program is `"kind": "program"` and `"format": 2`, with one `"unpack": "folder"` download
for each platform, the program's path in `runs` and its size on disk in `installed_bytes`.
It goes in the index's `programs` list, which builds that cannot run one never read.

## Staging a model release

Keep weights outside Git. Follow the pack README and put only the files hosted
by this repository in a folder named after the tag in the download URLs.
A manifest update can reuse an existing release when the files are unchanged.

```
python scripts/check.py --release ../assets/nemotron-diarization-1.0
```

Pass several folders to check a batch. The check compares names, sizes and
SHA-256 hashes with all manifests using each tag. Review the upstream licences
and notices before publishing. Once the files are public, run
`python scripts/check.py --fetch --only <id>` to verify the whole pack,
including shared downloads, before merging the catalogue change.

## Licence

The files in this repository are GPL-3.0, the same as Lumit. Each model keeps its own
licence, named in its manifest and in its README.
