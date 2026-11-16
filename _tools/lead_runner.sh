#!/bin/bash
# queue the Lead spot-check behind the shared GPU lock, log everything
flock -w 7200 $HOME/tt56_gpu.lock bash $HOME/lead_spotcheck.sh "0 32" > $HOME/lead_spotcheck.log 2>&1
echo "LEAD_RC=$?" >> $HOME/lead_spotcheck.log
echo "LEAD_SPOTCHECK_FINISHED $(date -Is)" >> $HOME/lead_spotcheck.log