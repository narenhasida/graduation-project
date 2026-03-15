from tensorboard.backend.event_processing import event_accumulator
ea = event_accumulator.EventAccumulator('experiments/baseline_cnn/logs')
ea.Reload()
print(ea.Tags())