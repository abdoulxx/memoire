import 'dart:convert';

import 'package:flutter/services.dart' show AssetBundle;

import '../models/scenario.dart';
import '../models/simulation_export.dart';

/// Lit les JSON de `assets/simulation/` (ecrits hors ligne par
/// `mdrift exporter-simulation`). Fonctionne entierement sans reseau : les
/// donnees sont embarquees dans l'application (regle n6 et A2 du cahier des
/// charges mobile).
class SimulationRepository {
  SimulationRepository(this._bundle);

  final AssetBundle _bundle;
  final Map<Scenario, SimulationExport> _cache = {};

  Future<SimulationExport> load(Scenario scenario) async {
    final cached = _cache[scenario];
    if (cached != null) {
      return cached;
    }
    final raw = await _bundle.loadString(scenario.assetPath);
    final export = SimulationExport.fromJson(jsonDecode(raw) as Map<String, dynamic>);
    _cache[scenario] = export;
    return export;
  }
}
