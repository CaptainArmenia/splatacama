#!/bin/bash
# fit.sh <points> <out> <steps> <budget> <big>   trains the cliff (Pircas de Amaro) from cliff/t
cd ~/datasets/pircas-work; D=near/pirca2-05/cliff; V=tools/ext/msplat/.venv2/bin/python
[ -f $D/t/eyes_for_$1 ] || { bash near/far/wait.sh 9 $V tools/near_eyes.py pirca2-05-c3 $D/$1.npz $D/t --splats shore/pirca2-05-c3/_s.splat --land v4 --radius 400 --n 48 > $D/eyes.log 2>&1 && rm -f $D/t/eyes_for_* && touch $D/t/eyes_for_$1; }
tail -2 $D/eyes.log | cut -c1-300
bash near/far/wait.sh 13 $V tools/near_fit.py pirca2-05-c3 $D/t $D/$1.npz - $D/$2.splat --bits $D/t/bits.npz --shore --radius 400 --steps $3 --budget $4 --big $5 --edge-on 0 > $D/$2.log 2>&1; tail -6 $D/$2.log | cut -c1-400
