#!/bin/sh
# home.sh [HOME.env]: at home, beside run.sh on the machine: gate R (docs/ladder.md) as soon as the machine's 512^3 net is ready, and everything small brought home; it also says when gate P asks
# The answer by the rule written down before: 25 % or less yes, over 30 % no, between: nothing is sent, it is decided by hand (run.sh waits 45 minutes)
# What is private stays out of the repo: HOME.env (else the variable HOME_ENV, else home.env beside this file, which git leaves alone), a file of lines NAME=VALUE for the shell:
#   R    a command that runs a line on the machine, such as: ssh -i KEY -p PORT USER@HOST          D  the run's folder there (/data/full)
#   H    a folder here for what comes home                                                       LADDER  the real boxes of docs/ladder.md
#   V    the folder of `tools/hold.py prep`, with v3's answers in V/v3                            PYTHON  python with numpy and scipy (python3)
#   LOCK a command before what needs the card here (nothing)                                     Q  seconds between looks (120)
#   and whatever out/bignet needs here (NWC_MCC, NWC_CACHE, PATH), with `export` before it
E=${1:-${HOME_ENV:-$(dirname "$0")/home.env}}; [ ! -e "$E" ] || . "$E"
R=${R:?a command that runs a line on the machine} H=${H:?a folder for what comes home}; D=${D:-/data/full} P=${PYTHON:-python3} S=$(cd "$(dirname "$0")/.." && pwd) L=${LADDER:?the folder of the real boxes} V=${V:?the folder of hold.py prep} LOCK=${LOCK:-} Q=${Q:-120}
HOLD=${HOLD:-$S/tools/hold.py} X=; [ ! -e "$S/out/bignet.exe" ] || X=.exe; own() { cygpath -m "$1" 2> /dev/null || echo "$1"; }
mkdir -p $H; cd $H || exit 1; e=$(($(date +%s) + 50400)); say() { echo "$(date -u +%T) $*"; }
size() { $R "stat -c %s $D/$1 2> /dev/null" < /dev/null | tr -dc 0-9; }
bring() { z=$(size $1); [ -n "$z" ] || return 1; [ "$(stat -c %s $2 2> /dev/null)" = "$z" ] && return 0; $R "cat $D/$1" < /dev/null > $2.part && [ "$(stat -c %s $2.part)" = "$z" ] && mv $2.part $2; }
while [ $(date +%s) -lt $e ]; do
  $R "cd $D && tar czf - --warning=no-file-changed \$(ls -d log failed train.txt val.txt gate/*.txt gate/*.tsv */train.tsv */val.tsv */net.txt *.tsv score.txt emptied.txt gpu.csv arm 2> /dev/null)" < /dev/null > now.tgz.part && tar tzf now.tgz.part > /dev/null 2>&1 && mv now.tgz.part now.tgz && tar xzf now.tgz
  if [ ! -e R.txt ] && [ -n "$(size b/ready)" ]; then
    mkdir -p b; bring b/net.nwc b/net.nwc && cp b/net.txt b/keep.txt && { say "gate R: the net is here"; cp b/keep.txt b/net.txt
      $LOCK $P $HOLD run $(own $H)/b/net.nwc $L $V $(own $H)/r --side 512 --bignet $(own $S)/out/bignet$X > r.log 2>&1 && $P $HOLD read $L $V b=$(own $H)/r v3=$V/v3 > R.part && mv R.part R.txt && cat R.txt || say "gate R could not be measured: $(tail -n 1 r.log | cut -c1-200)"
      w=$(awk '$1 == "b" { for (i = 1; i < NF; i++) if ($i == "|") { print $(i + 1); exit } }' R.txt); a=$(awk -v w="${w:-x}" 'BEGIN { print (w !~ /^[0-9.]+$/ ? "nothing" : w <= 25 ? "yes" : w > 30 ? "no" : "between") }'); say "gate R: $w % wrong: $a"
      case $a in yes|no) $R ": > $D/R.$a" < /dev/null ;; *) say "DECIDE BY HAND: $R ': > $D/R.yes' or R.no, within 45 minutes" ;; esac; }; fi
  for g in P1 P2; do if grep -q "ASKS $g:" log 2> /dev/null && ! grep -q "^[0-9:]* $g: " log && [ ! -e $g.said ]; then : > $g.said; say "$(grep "ASKS $g:" log | tail -n 1)"; tail -n 12 gate/$g.txt | cut -c1-200; say "DECIDE BY HAND within 45 minutes: on the machine $D/$g.no, or $D/$g.yes$([ $g = P1 ] && echo ' with the arm in it (a, w or y), and: even, for both kinds of look alike from there on')"; fi; done
  if grep -q FULLDONE log 2> /dev/null; then for n in a w y b c; do [ -z "$(size $n/net.nwc)" ] || { mkdir -p $n; bring $n/net.nwc $n/net.nwc; say "$n: $(stat -c %s $n/net.nwc) bytes"; }; done; tail -n 25 log | cut -c1-260; say HOMEDONE; exit 0; fi
  sleep $Q; done; say "14 hours over"
