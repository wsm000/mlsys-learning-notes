#!/bin/bash
# usage: t5_launch.sh <name> <script-on-vm60>
set -u
NAME=$1
SCRIPT=$2
mkdir -p $HOME/minisgl-task5-evidence
LOG=$HOME/minisgl-task5-evidence/$NAME.log
nohup flock -w 3600 $HOME/tt56_gpu.lock -c "bash $SCRIPT" > $LOG 2>&1 &
echo "LAUNCHED name=$NAME pid=$! log=$LOG"
