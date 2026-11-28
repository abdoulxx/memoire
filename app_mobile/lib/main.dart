import 'package:flutter/material.dart';

import 'screens/simulation_screen.dart';

void main() {
  runApp(const MemoireApp());
}

/// Application compagnon du memoire (dérive de concept, réentraînement).
/// Ce soir : seul l'onglet Simulation (lot A, hors ligne) est branché.
class MemoireApp extends StatelessWidget {
  const MemoireApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      debugShowCheckedModeBanner: false,
      title: 'Mémoire — dérive',
      theme: ThemeData(colorScheme: ColorScheme.fromSeed(seedColor: Colors.deepPurple)),
      darkTheme: ThemeData(
        colorScheme: ColorScheme.fromSeed(
          seedColor: Colors.deepPurple,
          brightness: Brightness.dark,
        ),
      ),
      home: const SimulationScreen(),
    );
  }
}
