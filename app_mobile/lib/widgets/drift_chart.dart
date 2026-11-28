import 'package:flutter/material.dart';

/// Couleurs imposees par le cahier des charges mobile (A2, §2).
class DriftColors {
  static const b0 = Color(0xFF8C95A3);
  static const p = Color(0xFFE8711F);
  static const seuil = Color(0xFF1F6FB5);
  static const alerte = Color(0xFFD32F2F);
  static const confirmation = Color(0xFF6A1B9A);
  static const promotion = Color(0xFF2E7D32);
  static const derive = Color(0xFF616161);
}

/// Un graphique score/seuil/alertes pour une strategie, avec les marqueurs
/// de derive, de confirmation et de promotion (A2). Dessine uniquement les
/// points deja "lus" (`revealedCount`) : les evenements n'apparaissent qu'au
/// moment ou la lecture les atteint, la ligne de debut de derive est elle
/// toujours visible (le cahier des charges ne la fait pas apparaitre
/// progressivement, a la difference des marqueurs de P).
class DriftChart extends StatelessWidget {
  const DriftChart({
    super.key,
    required this.title,
    required this.windowCount,
    required this.indices,
    required this.score,
    required this.seuil,
    required this.alerte,
    required this.revealedCount,
    required this.yMax,
    required this.lineColor,
    required this.currentWindow,
    this.driftStart,
    this.confirmations,
    this.promotions,
  });

  final String title;
  final int windowCount;
  final List<int> indices;
  final List<double> score;
  final List<double> seuil;
  final List<int> alerte;
  final int revealedCount;
  final double yMax;
  final Color lineColor;
  final int currentWindow;
  final int? driftStart;
  final List<int>? confirmations;
  final List<int>? promotions;

  @override
  Widget build(BuildContext context) {
    final confirmed = confirmations?.where((p) => p <= currentWindow).toList() ?? const [];
    final promoted = promotions?.where((p) => p <= currentWindow).toList() ?? const [];
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Text(title, style: Theme.of(context).textTheme.titleMedium),
        const SizedBox(height: 4),
        SizedBox(
          height: 170,
          width: double.infinity,
          child: CustomPaint(
            painter: _DriftChartPainter(
              windowCount: windowCount,
              indices: indices,
              score: score,
              seuil: seuil,
              alerte: alerte,
              revealedCount: revealedCount,
              yMax: yMax,
              lineColor: lineColor,
              driftStart: driftStart,
              confirmations: confirmed,
              promotions: promoted,
              gridColor: Theme.of(context).dividerColor,
            ),
          ),
        ),
      ],
    );
  }
}

class _DriftChartPainter extends CustomPainter {
  _DriftChartPainter({
    required this.windowCount,
    required this.indices,
    required this.score,
    required this.seuil,
    required this.alerte,
    required this.revealedCount,
    required this.yMax,
    required this.lineColor,
    required this.gridColor,
    this.driftStart,
    this.confirmations = const [],
    this.promotions = const [],
  });

  final int windowCount;
  final List<int> indices;
  final List<double> score;
  final List<double> seuil;
  final List<int> alerte;
  final int revealedCount;
  final double yMax;
  final Color lineColor;
  final Color gridColor;
  final int? driftStart;
  final List<int> confirmations;
  final List<int> promotions;

  double _x(int window, Size size) {
    if (windowCount <= 1) return 0;
    return window / (windowCount - 1) * size.width;
  }

  double _y(double value, Size size) {
    if (yMax <= 0) return size.height;
    return size.height - (value / yMax * size.height).clamp(0, size.height);
  }

  void _drawDashedVertical(Canvas canvas, Size size, double x, Paint paint) {
    const dash = 6.0;
    const gap = 4.0;
    var y = 0.0;
    while (y < size.height) {
      canvas.drawLine(Offset(x, y), Offset(x, (y + dash).clamp(0, size.height)), paint);
      y += dash + gap;
    }
  }

  @override
  void paint(Canvas canvas, Size size) {
    canvas.drawRect(
      Rect.fromLTWH(0, 0, size.width, size.height),
      Paint()..color = gridColor.withValues(alpha: 0.08),
    );

    final n = revealedCount.clamp(0, indices.length);
    if (n == 0) return;

    if (driftStart != null) {
      _drawDashedVertical(
        canvas,
        size,
        _x(driftStart!, size),
        Paint()
          ..color = DriftColors.derive
          ..strokeWidth = 1.5,
      );
    }

    for (final position in confirmations) {
      _drawDashedVertical(
        canvas,
        size,
        _x(position, size),
        Paint()
          ..color = DriftColors.confirmation
          ..strokeWidth = 2,
      );
    }
    for (final position in promotions) {
      _drawDashedVertical(
        canvas,
        size,
        _x(position, size),
        Paint()
          ..color = DriftColors.promotion
          ..strokeWidth = 2,
      );
    }

    final seuilPath = Path();
    final scorePath = Path();
    for (var i = 0; i < n; i++) {
      final x = _x(indices[i], size);
      final ySeuil = _y(seuil[i], size);
      final yScore = _y(score[i], size);
      if (i == 0) {
        seuilPath.moveTo(x, ySeuil);
        scorePath.moveTo(x, yScore);
      } else {
        seuilPath.lineTo(x, ySeuil);
        scorePath.lineTo(x, yScore);
      }
    }
    canvas.drawPath(
      seuilPath,
      Paint()
        ..color = DriftColors.seuil
        ..style = PaintingStyle.stroke
        ..strokeWidth = 1.5,
    );
    canvas.drawPath(
      scorePath,
      Paint()
        ..color = lineColor
        ..style = PaintingStyle.stroke
        ..strokeWidth = 2,
    );

    final alertPaint = Paint()..color = DriftColors.alerte;
    for (var i = 0; i < n; i++) {
      if (alerte[i] == 1) {
        canvas.drawCircle(Offset(_x(indices[i], size), _y(score[i], size)), 3, alertPaint);
      }
    }
  }

  @override
  bool shouldRepaint(covariant _DriftChartPainter oldDelegate) {
    return revealedCount != oldDelegate.revealedCount ||
        confirmations.length != oldDelegate.confirmations.length ||
        promotions.length != oldDelegate.promotions.length;
  }
}
