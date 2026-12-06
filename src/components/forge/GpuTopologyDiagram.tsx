import type { HaloConfig } from "@/lib/halo-config";
import type { CheckStatus } from "@/lib/halo-validation";

interface GpuTopologyDiagramProps {
  config: HaloConfig;
  validationStatus: CheckStatus;
}

export function GpuTopologyDiagram({ config, validationStatus }: GpuTopologyDiagramProps) {
  const borderToneClass =
    validationStatus === "error"
      ? "border-status-error"
      : validationStatus === "warning"
        ? "border-status-warn"
        : "border-border";
  const {
    gpu_count: gpus,
    gpu_type: gpuType,
    expert_parallel_size: ep,
    expert_tensor_parallel_size: etp,
    context_parallel_size: cp,
    tensor_parallel_size: tp,
    pipeline_parallel_size: pp,
    per_device_train_batch_size: microBatch,
    gradient_accumulation_steps: gradAccum,
  } = config;

  const modelShards = Math.max(1, cp * tp * pp);
  const dpReplicas = Math.max(1, Math.floor(gpus / modelShards));
  const effectiveBatch = Math.max(1, microBatch) * Math.max(1, gradAccum) * dpReplicas;

  const gridCols =
    gpus === 1
      ? "grid-cols-1 max-w-[200px]"
      : gpus === 4
        ? "grid-cols-2 sm:grid-cols-4"
        : "grid-cols-2 sm:grid-cols-4";

  const activeAxes = [
    ep > 1 ? { key: "EP", label: `Experts ÷${ep}`, colorClass: "bg-parallel-ep" } : null,
    etp > 1 ? { key: "ETP", label: `Expert tensors ÷${etp}`, colorClass: "bg-parallel-etp" } : null,
    cp > 1 ? { key: "CP", label: `Context ÷${cp}`, colorClass: "bg-parallel-cp" } : null,
    tp > 1 ? { key: "TP", label: `Tensors ÷${tp}`, colorClass: "bg-parallel-tp" } : null,
    pp > 1 ? { key: "PP", label: `Stages ÷${pp}`, colorClass: "bg-parallel-pp" } : null,
  ].filter((a): a is NonNullable<typeof a> => a !== null);

  return (
    <div
      data-testid="gpu-topology-diagram"
      data-validation-status={validationStatus}
      className={`rounded-md border bg-surface-inset p-3 transition-colors ${borderToneClass}`}
    >
      <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <span className="font-mono text-xs font-semibold text-foreground">
            {gpus}× {gpuType}
          </span>
          <span className="font-mono text-[11px] text-muted-foreground">
            global batch {effectiveBatch}
          </span>
        </div>
        <div className="flex flex-wrap items-center gap-2.5">
          {activeAxes.length === 0 ? (
            <span className="font-mono text-[11px] text-muted-foreground">DP / FSDP only</span>
          ) : (
            activeAxes.map((axis) => (
              <span
                key={axis.key}
                className="inline-flex items-center gap-1.5 font-mono text-[11px] text-muted-foreground"
              >
                <span className={`h-2 w-2 rounded-xs ${axis.colorClass}`} aria-hidden="true" />
                {axis.label}
              </span>
            ))
          )}
        </div>
      </div>

      <div
        className={`grid gap-1.5 ${gridCols}`}
        role="img"
        aria-label={`GPU layout across ${gpus} ${gpuType} GPUs with EP=${ep}, ETP=${etp}, CP=${cp}, TP=${tp}, PP=${pp}`}
      >
        {Array.from({ length: gpus }, (_, idx) => {
          const epRank = idx % Math.max(1, ep);
          const etpRank = idx % Math.max(1, etp);
          const tpRank = idx % Math.max(1, tp);
          const cpRank = Math.floor(idx / Math.max(1, tp)) % Math.max(1, cp);
          const ppStage = Math.floor((idx * Math.max(1, pp)) / gpus);
          const hasAnyParallel = ep > 1 || etp > 1 || cp > 1 || tp > 1 || pp > 1;

          return (
            <div
              key={idx}
              className="rounded border border-border bg-card px-2 py-1.5 font-mono text-[10px]"
            >
              <div className="mb-1 flex items-center justify-between text-muted-foreground">
                <span className="font-semibold text-foreground">G{idx}</span>
                <span>{gpuType}</span>
              </div>
              <div className="flex flex-wrap gap-1">
                {ep > 1 && (
                  <span className="rounded-xs border border-parallel-ep/40 bg-parallel-ep/15 px-1 py-0.5 text-parallel-ep">
                    E{epRank}
                  </span>
                )}
                {etp > 1 && (
                  <span className="rounded-xs border border-parallel-etp/40 bg-parallel-etp/15 px-1 py-0.5 text-parallel-etp">
                    ET{etpRank}
                  </span>
                )}
                {cp > 1 && (
                  <span className="rounded-xs border border-parallel-cp/40 bg-parallel-cp/15 px-1 py-0.5 text-parallel-cp">
                    C{cpRank}
                  </span>
                )}
                {tp > 1 && (
                  <span className="rounded-xs border border-parallel-tp/40 bg-parallel-tp/15 px-1 py-0.5 text-parallel-tp">
                    T{tpRank}
                  </span>
                )}
                {pp > 1 && (
                  <span className="rounded-xs border border-parallel-pp/40 bg-parallel-pp/15 px-1 py-0.5 text-parallel-pp">
                    P{ppStage}
                  </span>
                )}
                {!hasAnyParallel && (
                  <span className="rounded-xs border border-border bg-secondary px-1 py-0.5 text-muted-foreground">
                    DP{idx}
                  </span>
                )}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
