"""Add read-only camera score bindings in the build tree of either trainer.

The binding template belongs to InstantGS e2a14b9 (Apache-2.0). Only the
generated copy is changed. The checkout and its TrainingState ABI stay intact.
"""
from pathlib import Path
from torch.utils.cpp_extension import BuildExtension


NATIVE = Path(__file__).resolve().parents[1]/'instantmap/instantgs/native'


class TrainingExtension(BuildExtension):
    def build_extensions(self):
        extension = next(ext for ext in self.extensions if ext.name == '_instantgs')
        binding = 'instantgs/interface/training.cpp'
        hook = '    .def("train_step", &TrainingState::train_step, py::arg("iteration"))'
        source = Path(binding).read_text()
        if extension.sources.count(binding) != 1 or source.count(hook) != 1:
            raise RuntimeError('Unexpected InstantGS binding. Use InstantGS e2a14b9.')
        replacement = (hook + '\n'
                       '    .def("quality_plan", &training_quality::plan)\n'
                       '    .def("record_quality", &training_quality::record, py::arg("step"),\n'
                       '         py::arg("batch_index"), py::arg("output"), py::arg("row"))')
        generated = ('// Adapted by InstantMAP for per-camera training scores.\n'
                     '#include "training_quality.h"\n' + source.replace(hook, replacement))
        target = Path(self.build_temp).resolve()/'bindings/training.cpp'
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists() or target.read_text() != generated:
            target.write_text(generated)
        extension.sources[extension.sources.index(binding)] = str(target)
        extension.sources.append(str(NATIVE/'training_quality.cu'))
        extension.include_dirs.append(str(NATIVE))
        extension.depends.append(str(NATIVE/'training_quality.h'))
        super().build_extensions()
