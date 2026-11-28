import 'package:flutter/material.dart';
import 'package:flutter/services.dart' show rootBundle;

import '../controllers/playback_controller.dart';
import '../models/playback_metrics.dart';
import '../models/scenario.dart';
import '../models/simulation_export.dart';
import '../services/simulation_repository.dart';
import '../widgets/chart_legend.dart';
import '../widgets/drift_chart.dart';

/// Onglet "Simulation" (lot A, A2) : rejoue hors ligne un export deja
/// calcule par `mdrift exporter-simulation`, pour S1 a S4. Aucune requete
/// reseau : tout vient de `assets/simulation/` (regle n6 du cahier des
/// charges mobile).
class SimulationScreen extends StatefulWidget {
  const SimulationScreen({super.key});

  @override
  State<SimulationScreen> createState() => _SimulationScreenState();
}

class _SimulationScreenState extends State<SimulationScreen> {
  late final SimulationRepository _repository = SimulationRepository(rootBundle);
  final PlaybackController _controller = PlaybackController();

  Scenario _scenario = Scenario.soudaine;
  SimulationExport? _export;
  bool _loading = true;
  String? _error;

  static const _speeds = [1.0, 4.0, 16.0];

  @override
  void initState() {
    super.initState();
    _controller.addListener(_onPlaybackChanged);
    _loadScenario(_scenario);
  }

  void _onPlaybackChanged() => setState(() {});

  Future<void> _loadScenario(Scenario scenario) async {
    setState(() {
      _loading = true;
      _error = null;
    });
    try {
      final export = await _repository.load(scenario);
      _controller.setExport(export);
      setState(() {
        _export = export;
        _loading = false;
      });
    } catch (error) {
      setState(() {
        _error = 'indisponible';
        _loading = false;
      });
    }
  }

  @override
  void dispose() {
    _controller.removeListener(_onPlaybackChanged);
    _controller.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final export = _export;
    return Scaffold(
      appBar: AppBar(title: const Text('Simulation')),
      body: SafeArea(
        child: _loading
            ? const Center(child: CircularProgressIndicator())
            : _error != null
                ? Center(child: Text(_error!))
                : export == null
                    ? const Center(child: Text('indisponible'))
                    : _buildContent(export),
      ),
    );
  }

  Widget _buildContent(SimulationExport export) {
    final yMax = _computeYMax(export);
    final metricsB0 = PlaybackMetrics.compute(
      series: export.static0,
      verite: export.verite,
      revealedCount: _controller.revealedCount,
      currentWindow: _controller.currentWindow,
    );
    final metricsP = PlaybackMetrics.compute(
      series: export.proposed,
      verite: export.verite,
      revealedCount: _controller.revealedCount,
      currentWindow: _controller.currentWindow,
    );

    return SingleChildScrollView(
      padding: const EdgeInsets.all(16),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(
            'Exemple : rejeu ${export.machine}, graine ${export.graine}',
            style: const TextStyle(fontStyle: FontStyle.italic, fontSize: 14),
          ),
          const SizedBox(height: 12),
          _scenarioSelector(),
          const SizedBox(height: 12),
          _playbackControls(export),
          const SizedBox(height: 12),
          const ChartLegend(),
          const SizedBox(height: 16),
          DriftChart(
            title: 'Modèle figé (B0)',
            windowCount: export.fenetres,
            indices: export.indices,
            score: export.static0.score,
            seuil: export.static0.seuil,
            alerte: export.static0.alerte,
            revealedCount: _controller.revealedCount,
            yMax: yMax,
            lineColor: DriftColors.b0,
            currentWindow: _controller.currentWindow,
            driftStart: export.debutDerive,
          ),
          _counters(metricsB0),
          const SizedBox(height: 20),
          DriftChart(
            title: 'Stratégie proposée (P)',
            windowCount: export.fenetres,
            indices: export.indices,
            score: export.proposed.score,
            seuil: export.proposed.seuil,
            alerte: export.proposed.alerte,
            revealedCount: _controller.revealedCount,
            yMax: yMax,
            lineColor: DriftColors.p,
            currentWindow: _controller.currentWindow,
            driftStart: export.debutDerive,
            confirmations: export.proposed.confirmations,
            promotions: export.proposed.promotions,
          ),
          _counters(metricsP),
        ],
      ),
    );
  }

  double _computeYMax(SimulationExport export) {
    double maxValue = 0;
    for (final value in [...export.static0.score, ...export.static0.seuil,
        ...export.proposed.score, ...export.proposed.seuil]) {
      if (value > maxValue) maxValue = value;
    }
    return maxValue <= 0 ? 1 : maxValue * 1.1;
  }

  Widget _scenarioSelector() {
    return DropdownButton<Scenario>(
      value: _scenario,
      isExpanded: true,
      items: Scenario.values
          .map((scenario) => DropdownMenuItem(value: scenario, child: Text(scenario.label)))
          .toList(),
      onChanged: (scenario) {
        if (scenario == null) return;
        setState(() => _scenario = scenario);
        _loadScenario(scenario);
      },
    );
  }

  Widget _playbackControls(SimulationExport export) {
    return Row(
      children: [
        IconButton(
          icon: Icon(_controller.isPlaying ? Icons.pause : Icons.play_arrow),
          tooltip: _controller.isPlaying ? 'Pause' : 'Lecture',
          onPressed: () => _controller.isPlaying ? _controller.pause() : _controller.play(),
        ),
        IconButton(
          icon: const Icon(Icons.restart_alt),
          tooltip: 'Recommencer',
          onPressed: _controller.restart,
        ),
        const SizedBox(width: 12),
        ..._speeds.map(
          (speed) => Padding(
            padding: const EdgeInsets.only(right: 6),
            child: ChoiceChip(
              label: Text('×${speed.toInt()}'),
              selected: _controller.speed == speed,
              onSelected: (_) => _controller.setSpeed(speed),
            ),
          ),
        ),
        const Spacer(),
        Text('${_controller.currentWindow} / ${export.fenetres - 1}'),
      ],
    );
  }

  Widget _counters(PlaybackMetrics metrics) {
    return Padding(
      padding: const EdgeInsets.only(top: 4),
      child: Wrap(
        spacing: 16,
        children: [
          Text('Fausses alertes cumulées : ${metrics.faussesAlertes}'),
          Text('Réentraînements : ${metrics.reentrainements}'),
        ],
      ),
    );
  }
}
