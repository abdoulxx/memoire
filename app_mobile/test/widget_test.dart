import 'package:app_mobile/main.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  testWidgets('onglet Simulation se charge hors ligne depuis les assets', (
    WidgetTester tester,
  ) async {
    // runAsync : le chargement de l'asset passe par de vraies E/S fichier,
    // que les pump() simules ne font pas avancer seuls. Pas de
    // pumpAndSettle : le CircularProgressIndicator anime indefiniment.
    await tester.pumpWidget(const MemoireApp());
    await tester.runAsync(() => Future<void>.delayed(const Duration(milliseconds: 200)));
    await tester.pump();

    expect(find.text('Simulation'), findsOneWidget);
    expect(find.textContaining('Exemple : rejeu'), findsOneWidget);
    // Chaque libelle apparait deux fois : une fois dans la legende, une fois
    // comme titre du graphique correspondant.
    expect(find.text('Modèle figé (B0)'), findsNWidgets(2));
    expect(find.text('Stratégie proposée (P)'), findsNWidgets(2));
  });
}
