import 'package:flutter/material.dart';

import 'drift_chart.dart';

/// Legende partagee par les deux graphiques. Police >= 14 (cahier des
/// charges mobile, A2).
class ChartLegend extends StatelessWidget {
  const ChartLegend({super.key});

  @override
  Widget build(BuildContext context) {
    final style = const TextStyle(fontSize: 14);
    return Wrap(
      spacing: 16,
      runSpacing: 6,
      children: [
        _entry(DriftColors.b0, 'Modèle figé (B0)', style),
        _entry(DriftColors.p, 'Stratégie proposée (P)', style),
        _entry(DriftColors.seuil, 'Seuil', style),
        _entry(DriftColors.alerte, 'Alerte', style),
        _entry(DriftColors.confirmation, 'Dérive confirmée', style),
        _entry(DriftColors.promotion, 'Nouveau modèle', style),
      ],
    );
  }

  Widget _entry(Color color, String label, TextStyle style) {
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: [
        Container(width: 14, height: 14, color: color),
        const SizedBox(width: 6),
        Text(label, style: style),
      ],
    );
  }
}
