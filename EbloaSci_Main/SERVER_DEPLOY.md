# EbloaSci Server Deploy

```bash
cd /root/offline
rm -rf EbloaSci
tar -xzf EbloaSci_full_project.tar.gz
cd EbloaSci
source /root/qwen-env/bin/activate
bash run_ebloa_agent.sh
```

Default dataset: `data/tasks/public_health/datasets/ebloa/03_update_to_2026_05_27`.

Useful aliases:

```bash
bash run_ebloa_agent.sh history
bash run_ebloa_agent.sh initial
bash run_ebloa_agent.sh second
bash run_ebloa_agent.sh latest
```

Latest outputs are written to `outputs/ebloasci_runs/03_update_to_2026_05_27` unless an explicit output directory is provided.