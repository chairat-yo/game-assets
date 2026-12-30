# waiting for a turn cheaply: qfirst (is my ticket $tk the first one that is alive? starts no program), qnap (short pause when first, longer when others are before me)
Q_=0
qnap() { if [ $Q_ = 1 ]; then sleep .5; else sleep 4; fi; }
qfirst() { local t p; Q_=0; for t in work/qg/*; do [ -e "$t" ] || continue; p=${t##*_}; if kill -0 "$p" 2>/dev/null; then [ "$t" = "$tk" ] && { Q_=1; return 0; }; return 1; else rm -f "$t"; fi; done; Q_=1; return 0; }
