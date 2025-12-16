Start a tmux session, launch training, and detach:

```bash
tmux new -s proto-train
# inside tmux
g5 train v1
```
detach so it keeps running

`Ctrl+b then d`

Later, to reattach and check logs:

```bash
tmux attach -t proto-train
```

```bash
# or just tail logs
tail -f runs/proto/logs/log.txt
```