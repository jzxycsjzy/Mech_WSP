from autosaddler.v2.core.policies import TaskSelection


class PlannedTaskSelectionPolicy:
    """Replay a frozen homogeneous epoch plan, including each unpadded tail batch."""

    def __init__(self, batches, start_iteration=0):
        if type(start_iteration) is not int or start_iteration < 0:
            raise ValueError("start_iteration must be a nonnegative integer")
        self.start_iteration = start_iteration
        self.batches = tuple(tuple(batch) for batch in batches)
        self.case_ids = tuple(key for batch in self.batches for key in batch)
        if not self.batches or any(not batch for batch in self.batches):
            raise ValueError("Batch plan must be nonempty")
        if len(self.case_ids) != len(set(self.case_ids)):
            raise ValueError("Batch plan must cover unique case IDs")

    def select(self, cases, iteration):
        ids = tuple(case.case_id for case in cases)
        if len(ids) != len(set(ids)) or set(ids) != set(self.case_ids):
            raise ValueError("Training cases differ from the frozen batch plan")
        if iteration < 0:
            raise ValueError("Iteration cannot be negative")
        absolute_iteration = iteration + self.start_iteration
        epoch, offset = divmod(absolute_iteration, len(self.batches))
        return TaskSelection(
            case_ids=self.batches[offset],
            provenance={
                "policy": "frozen_primary_constraint_batches",
                "iteration": iteration,
                "epoch": epoch,
                "batch_index": offset,
                "batches_per_epoch": len(self.batches),
                "epoch_order": list(self.case_ids),
                **(
                    {
                        "global_iteration": absolute_iteration,
                        "training_batch_offset": self.start_iteration,
                    }
                    if self.start_iteration
                    else {}
                ),
            },
        )
