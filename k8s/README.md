# Kubernetes Deployment (Prometheus Operator / GPU Operator)

These manifests deploy **GPU-Watchdog** into any Kubernetes cluster running the NVIDIA GPU Operator and `kube-prometheus-stack`.

## Deploy

```bash
kubectl apply -f k8s/dcgm-exporter-daemonset.yaml
kubectl apply -f k8s/servicemonitor.yaml
kubectl apply -f k8s/prometheusrule.yaml
```

## Verify Alerts in Cluster

```bash
# Run the chaos/stress Job (replace image with your registry push if needed)
kubectl apply -f k8s/simulator-job.yaml
kubectl -n gpu-observability logs -f job/gpu-watchdog-leak-test

# Inspect firing rules via Prometheus port-forward
kubectl -n monitoring port-forward svc/kube-prometheus-stack-prometheus 9090:9090
```

> **Note:** On clusters where NVIDIA GPU Operator already manages `dcgm-exporter`, skip `dcgm-exporter-daemonset.yaml` and apply only `prometheusrule.yaml` (and adjust `servicemonitor.yaml` label selectors to match your GPU Operator release).
