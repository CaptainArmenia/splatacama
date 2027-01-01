# Running things without running out of memory

Chapter 1. Each tool in its own words, taken from the tool itself by `tools/tool_docs.py`. Paths are relative to the pipeline folder.

## tools/uvp.sh

```text
uvp.sh <script.py> ...   python with what the pipeline's tools need (light runs; heavy ones: tools/capped.sh <GB> tools/uvp.sh ...)
```

## tools/capped.sh

```text
capped.sh <GB> <command> ...   runs one heavy command with a ceiling on its memory. 2026-12-26: two depth runs at once took 57 GB of this 48 GB Mac
and it crashed. Refuses to start if another capped run is going, or if less than <GB> + 8 GB is free. Every second: stops the command if it (with its
children) passes <GB>, if the system has under 15% free, or if swap has grown by 3 GB. PyTorch on the graphics chip gets the same ceiling, so that it
gives an error by itself.
```

## near/far/wait.sh

```text
wait.sh <GB> <command> ...   tools/capped.sh, asking again every 10 s while another heavy run is going or memory is short (up to 90 minutes). Who has
waited longest goes first: the same tickets as Run in tools/near_ground.py; FIRST=1: before everyone else; RANK=1, RANK=2, ...: in that order, before
those without a rank
```

## near/far/light.sh

```text
light.sh <GB> <command> ...   lighter processor work beside the queue (not on the graphics chip): starts only with 55 % of the memory free, and stops
the command when it passes <GB>, when less than 30 % is free or when swap grew by 2 GB. One at a time. OK=50 before it: a job of up to 7 GB may start
with 50 % free (it's still stopped at 30)
```

## near/far/hold.sh

```text
hold.sh "<pgrep pattern>"   keeps everyone without FIRST=1 waiting for the graphics chip as long as a command like that runs, also between its heavy
steps (else the depths of another scene take the slot there, 40 photos at a time)
```

## near/far/after.sh

```text
after.sh <pattern of a running command> <command> ...   waits until no process matches the pattern (its driver has ended), then runs the command
```

## near/far/tonight.sh

```text
tonight.sh <command> ...   runs it in the coming night, when nobody uses the computer: from FROM=0 o'clock on, as soon as no key or mouse was touched
for AWAY=20 minutes, at LATEST=3 o'clock in any case, and only on mains (on battery it waits on, until 8). Start it as a background task: caffeinate
-i -s bash near/far/tonight.sh ...
```

## tools/tool_docs.py

```text
tool_docs.py <docs folder, e.g. ~/repos/splatacama-publish/docs/reconstruction/tools> [--check]
The reference part of the documentation in the app's repository: every tool of the pipeline in its own words (its docstring, or the comment at a shell
script's top), grouped by step, one page a group. Run it again whenever a tool changed; it writes only what differs. --check writes nothing: it says
what would change, which tools are in no group, and what looks private.
The repository is public: home folders are written as ~, and anything that looks like a mail address, a key or a private name stops it.
```

## tools/export_scripts.py

```text
export_scripts.py <repository>/pipeline [--check]   copies the scripts that build the scenes into the app's public repository, so that they have a
history and exist in more than one place

Which: every tool the documentation describes (the lists in tool_docs.py), all helpers in near/far/, the folders open_face, cliff_photos, pano_hills,
moving_sea and far_coast, whatever those call, and the changes made to the trainer's source (*.patch). Not copied: photos, measurements, models, the
scenes' settings (scenes.json), the working ledger, other people's code (tools/ext, tools/dap, ...), keys, and older scripts nothing uses any more.

The originals in the pipeline folder are the ones that run. Change those, then run this and commit. It copies byte for byte, takes away what it copied
earlier and is gone now, and leaves the folder's own README.md alone. It writes nothing at all if a script holds a home folder's name, an e-mail
address, something like a key, or a word of the private list (a file outside every repository one regular expression a line).
--check: only says what would change (exit code 1 if anything would).
```
