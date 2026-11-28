/// Modele du JSON ecrit par `mdrift exporter-simulation`
/// (voir `src/evaluation/simulation_export.py`, D52, D53).
///
/// Chaque champ ici a une source : aucun nombre n'est invente dans l'app
/// (regle n6 du cahier des charges mobile) — tout vient de ce JSON, lui-meme
/// relu depuis les traces d'un rejeu deja effectue.
library;

class StrategySeries {
  final List<double> score;
  final List<double> seuil;
  final List<int> alerte;

  /// Non nul seulement pour la strategie `proposed` (P) : positions de
  /// fenetre (dans le flux complet, pas dans `indices`) ou la derive a ete
  /// confirmee / ou un challenger a ete promu.
  final List<int>? confirmations;
  final List<int>? promotions;

  const StrategySeries({
    required this.score,
    required this.seuil,
    required this.alerte,
    this.confirmations,
    this.promotions,
  });

  factory StrategySeries.fromJson(Map<String, dynamic> json) {
    return StrategySeries(
      score: (json['score'] as List).map((v) => (v as num).toDouble()).toList(),
      seuil: (json['seuil'] as List).map((v) => (v as num).toDouble()).toList(),
      alerte: (json['alerte'] as List).map((v) => (v as num).toInt()).toList(),
      confirmations: (json['confirmations'] as List?)
          ?.map((v) => (v as num).toInt())
          .toList(),
      promotions: (json['promotions'] as List?)?.map((v) => (v as num).toInt()).toList(),
    );
  }
}

class SimulationExport {
  final String source;
  final String machine;
  final int graine;
  final String scenario;
  final int? debutDerive;
  final int fenetres;

  /// Indices de fenetre retenus par le sous-echantillonnage non uniforme
  /// (D53) : `score[i]`, `seuil[i]`, `alerte[i]` et `verite[i]` decrivent
  /// tous la fenetre numero `indices[i]` du flux complet.
  final List<int> indices;
  final StrategySeries static0;
  final StrategySeries proposed;
  final List<int> verite;

  const SimulationExport({
    required this.source,
    required this.machine,
    required this.graine,
    required this.scenario,
    required this.debutDerive,
    required this.fenetres,
    required this.indices,
    required this.static0,
    required this.proposed,
    required this.verite,
  });

  factory SimulationExport.fromJson(Map<String, dynamic> json) {
    final series = json['series'] as Map<String, dynamic>;
    return SimulationExport(
      source: json['source'] as String,
      machine: json['machine'] as String,
      graine: (json['graine'] as num).toInt(),
      scenario: json['scenario'] as String,
      debutDerive: (json['debut_derive'] as num?)?.toInt(),
      fenetres: (json['fenetres'] as num).toInt(),
      indices: (json['indices'] as List).map((v) => (v as num).toInt()).toList(),
      static0: StrategySeries.fromJson(series['static'] as Map<String, dynamic>),
      proposed: StrategySeries.fromJson(series['proposed'] as Map<String, dynamic>),
      verite: (json['verite'] as List).map((v) => (v as num).toInt()).toList(),
    );
  }
}
