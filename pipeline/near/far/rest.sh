#!/bin/bash
# rest.sh <near trial> <shore trial> <out folder> <scene> ...   once people.jpg was looked at: the near ground's second half, unthinned (near_ground.py --whole), then the shore on top of it with its pictures (shore1.sh), one scene after the other. Goes on with the next when one fails
cd ~/datasets/pircas-work; n=$1; N=$2; O=$3; shift 3
for s in "$@"; do
  site=$(tools/uvp.sh -c "import sys; sys.path.insert(0,'tools'); import visitor; print(visitor.site('$s'))")
  tools/uvp.sh tools/near_ground.py $s --new $n --from fit --looked --whole > near/$site/run_${n}b.log 2>&1; c=$?; echo "$(date +%H:%M) $s: near ground ended with $c"; [ $c = 0 ] || continue
  bash near/far/shore1.sh $s $n $N $O
done
