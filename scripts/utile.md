# Séquence pour une semaine
cat artifacts/simulated_weeks_state.json
PYTHONPATH=. python scripts/manage_simulated_weeks.py rotate
aws s3 cp s3://mlops-dvc-s3store/last-week/metadata.json -
aws s3 sync s3://mlops-dvc-s3store/last-week data/last-week
cat data/last-week/metadata.json
make drift-report

# Nettoyer et réinitialiser le monitoring
echo '{"next_index": 1}' > artifacts/simulated_weeks_state.json && \
aws s3 sync s3://mlops-dvc-s3store/simulated_weeks/week_00/ s3://mlops-dvc-s3store/last-week/ --delete && \
aws s3 sync s3://mlops-dvc-s3store/last-week data/last-week --delete && \
echo "Retour à la semaine 0" && cat data/last-week/metadata.json
PYTHONPATH=. bash scripts/reset_drift_monitoring.sh


# divers

PYTHONPATH=. python scripts/manage_simulated_weeks.py generate --force --upload-s3 
PYTHONPATH=. python scripts/validate_simulated_weeks.py
PYTHONPATH=. python scripts/visualize_drift.py