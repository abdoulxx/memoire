import 'dart:async';

import 'package:flutter/foundation.dart';

import '../models/simulation_export.dart';

/// Avance la lecture d'un export de simulation point par point (parmi les
/// `indices` sous-echantillonnes, pas fenetre par fenetre : D53).
///
/// Vitesse x1 = ~8 points/s, x4 et x16 multiplient ce rythme, comme demande
/// par le selecteur de vitesse du cahier des charges mobile (A2).
class PlaybackController extends ChangeNotifier {
  static const _baseInterval = Duration(milliseconds: 120);

  SimulationExport? _export;
  int _pointer = 0;
  double _speed = 1;
  Timer? _timer;

  SimulationExport? get export => _export;
  int get pointer => _pointer;
  double get speed => _speed;
  bool get isPlaying => _timer != null;

  int get currentWindow {
    final export = _export;
    if (export == null || export.indices.isEmpty) return 0;
    return export.indices[_pointer];
  }

  int get revealedCount => _pointer + 1;

  void setExport(SimulationExport export) {
    pause();
    _export = export;
    _pointer = 0;
    notifyListeners();
  }

  void play() {
    if (_export == null || _export!.indices.isEmpty) return;
    if (_pointer >= _export!.indices.length - 1) {
      _pointer = 0;
    }
    _timer?.cancel();
    final intervalMs = (_baseInterval.inMilliseconds / _speed).round();
    _timer = Timer.periodic(Duration(milliseconds: intervalMs), (_) => _advance());
    notifyListeners();
  }

  void pause() {
    _timer?.cancel();
    _timer = null;
    notifyListeners();
  }

  void restart() {
    pause();
    _pointer = 0;
    notifyListeners();
  }

  void setSpeed(double speed) {
    _speed = speed;
    if (isPlaying) {
      play();
    } else {
      notifyListeners();
    }
  }

  void _advance() {
    final export = _export;
    if (export == null) return;
    if (_pointer >= export.indices.length - 1) {
      pause();
      return;
    }
    _pointer++;
    notifyListeners();
  }

  @override
  void dispose() {
    _timer?.cancel();
    super.dispose();
  }
}
