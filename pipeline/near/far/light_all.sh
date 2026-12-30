#!/bin/bash
# light_all.sh   every live scene's phone file: what only it has and hangs in the air (tools/light_crumbs.py, dry), pictures in checks/light_crumbs
cd ~/datasets/pircas-work
for x in pirca11-b:pirca11:v3:v2 pirca12-b:pirca12:v2:v2 pirca13-c3:pirca13:v2:v2 pirca2-02-c3:pirca2-02:v2:v2 pirca2-03-c3:pirca2-03:v3:v2 pirca2-04-c3:pirca2-04:v5:v5 pirca2-06-c3:pirca2-06:v7:v7 pirca2-07-b:pirca2-07:v4:v4 pirca2-08-b:pirca2-08:v3:v5 pirca2-09-b:pirca2-09:v2:v2 pirca2-10-b:pirca2-10:v2:v2 pirca2-11-c3:pirca2-11:v2:v2 pozo-agua-dulce:pozo-agua-dulce:v4:v2 caleta-ardiles-4:caleta-ardiles-4:v8:v8 cactus:cactus:v3:v3; do
  IFS=: read s n v l <<< "$x"; f=env2/app/${n}_land_$v; echo "== $n $v"; [ -f $f.splat ] && [ -f ${f}_light.splat ] || { echo "   no such files: $f"; continue; }
  nice -n 10 tools/uvp.sh tools/light_crumbs.py $s $f.splat ${f}_light.splat - --land $l --threads 4 --pic checks/light_crumbs/$n.jpg --dry 2>&1 | head -5 | cut -c1-230
done
