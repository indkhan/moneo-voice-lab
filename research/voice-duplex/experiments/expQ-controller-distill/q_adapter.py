"""expQ backends share expJ's worker, timestamps, batching and playback alignment."""
from overlap import OverlapController


class ExperimentController(OverlapController):
    def configure(self, weights, load_student, load_controller):
        self.student = None
        if weights.startswith("student:"):
            from q_model import load_export

            # Q2 students lose STOP when the caller's request is in context; a reset at each reply fixed "Mm-hmm"
            # but not "Okay" (LOG 46). Q3 trains with that context instead, so no reset by default.
            self.reset_on_reply = weights.startswith("student:") and "+reset" in weights
            weights = weights.replace("+reset", "")
            self.device = self.torch.device("cpu")
            self.student = load_export(weights.removeprefix("student:").replace("+reset", ""))
        else:
            super().configure("head", load_student, load_controller)
            if weights == "head-gpu":
                self.device = self.torch.device("cuda")
                self.enc.to(self.device)
                self.ctl.to(self.device)
            elif weights == "head-int8":
                from torch.ao.quantization import quantize_dynamic

                for model in (self.enc, self.ctl):
                    model.tf = quantize_dynamic(model.tf, {self.torch.nn.Linear}, dtype=self.torch.qint8)
            else:
                raise ValueError(f"Unknown control {weights}")
        self.weights = weights

    def reset(self):
        if self.student is None:
            super().reset()
        else:
            self.state = None

    def predict(self, wav):
        if self.student is None:
            return super().predict(wav)
        logits, self.state = self.student.step(wav.unsqueeze(0), self.state)
        return logits
