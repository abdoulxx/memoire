import 'dart:convert';

import 'package:app_mobile/models/playback_metrics.dart';
import 'package:app_mobile/models/simulation_export.dart';
import 'package:flutter_test/flutter_test.dart';

const _sample = '''
{
  "source": "SMD",
  "machine": "machine-test",
  "graine": 7,
  "scenario": "S1",
  "debut_derive": 2,
  "fenetres": 5,
  "indices": [0, 1, 2, 3, 4],
  "series": {
    "static": {"score": [0.1, 0.2, 0.3, 0.9, 0.4], "seuil": [0.5, 0.5, 0.5, 0.5, 0.5], "alerte": [0, 0, 0, 1, 0]},
    "proposed": {"score": [0.1, 0.2, 0.3, 0.2, 0.1], "seuil": [0.5, 0.5, 0.5, 0.5, 0.5], "alerte": [0, 0, 0, 0, 0], "confirmations": [2], "promotions": [3]}
  },
  "verite": [0, 0, 1, 1, 0]
}
''';

void main() {
  test('SimulationExport.fromJson lit tous les champs du schema exporte', () {
    final export = SimulationExport.fromJson(jsonDecode(_sample) as Map<String, dynamic>);

    expect(export.machine, 'machine-test');
    expect(export.graine, 7);
    expect(export.debutDerive, 2);
    expect(export.fenetres, 5);
    expect(export.indices, [0, 1, 2, 3, 4]);
    expect(export.static0.alerte, [0, 0, 0, 1, 0]);
    expect(export.proposed.confirmations, [2]);
    expect(export.proposed.promotions, [3]);
  });

  test('PlaybackMetrics ne compte que les alertes sans verite (fausses alertes)', () {
    final export = SimulationExport.fromJson(jsonDecode(_sample) as Map<String, dynamic>);

    // Fenetre 3 (index 3) : alerte static = 1, mais verite = 1 -> detection, pas une fausse alerte.
    final metrics = PlaybackMetrics.compute(
      series: export.static0,
      verite: export.verite,
      revealedCount: export.indices.length,
      currentWindow: 4,
    );
    expect(metrics.faussesAlertes, 0);
  });

  test('PlaybackMetrics compte les reentrainements promus jusqu au point courant', () {
    final export = SimulationExport.fromJson(jsonDecode(_sample) as Map<String, dynamic>);

    final avant = PlaybackMetrics.compute(
      series: export.proposed,
      verite: export.verite,
      revealedCount: 3,
      currentWindow: 2,
    );
    final apres = PlaybackMetrics.compute(
      series: export.proposed,
      verite: export.verite,
      revealedCount: 5,
      currentWindow: 4,
    );
    expect(avant.reentrainements, 0);
    expect(apres.reentrainements, 1);
  });
}
