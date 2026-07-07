# Overnight chain: remaining Phase 1 supervised baselines, then Phase 2
# contrastive pretraining. Each stage logs under runs/.
$ErrorActionPreference = "Continue"
Set-Location D:\Iskander\knots
$py = "D:\Iskander\knots\.venv\Scripts\python.exe"

foreach ($target in @("alternating", "det_mod3", "det_mod5", "det_mod7", "volume")) {
    New-Item -ItemType Directory -Force "runs\sup_$target" | Out-Null
    & $py -m train.supervised --target $target --steps 40000 --eval-every 4000 `
        --views data/views100 --gauge random --dropout 0.1 `
        *> "runs\sup_$target\train.log"
}

New-Item -ItemType Directory -Force "runs\contrastive\base" | Out-Null
& $py -m train.contrastive --steps 200000 --batch-knots 512 --temp 0.1 `
    --views data/views100 --name base `
    *> "runs\contrastive\train.log"

"CHAIN DONE" | Out-File -Append "runs\chain.log"
