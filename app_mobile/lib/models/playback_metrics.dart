import 'simulation_export.dart';

/// Compteurs cumules jusqu'au point de lecture courant (A2 : "compteurs qui
/// defilent en temps reel"). Calcules a partir des seules donnees de l'export
/// — aucun chiffre invente.
class PlaybackMetrics {
  final int faussesAlertes;
  final int reentrainements;

  const PlaybackMetrics({required this.faussesAlertes, required this.reentrainements});

  factory PlaybackMetrics.compute({
    required StrategySeries series,
    required List<int> verite,
    required int revealedCount,
    required int currentWindow,
  }) {
    var fausses = 0;
    for (var i = 0; i < revealedCount; i++) {
      if (series.alerte[i] == 1 && verite[i] == 0) {
        fausses++;
      }
    }
    final promotions = series.promotions;
    final reentrainements =
        promotions == null ? 0 : promotions.where((p) => p <= currentWindow).length;
    return PlaybackMetrics(faussesAlertes: fausses, reentrainements: reentrainements);
  }
}
