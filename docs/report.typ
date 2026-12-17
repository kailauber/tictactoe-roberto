#let ink = rgb("#162b3a")
#let accent = rgb("#00665f")
#let muted = rgb("#435a68")
#let rule = rgb("#bfced2")
#let pale = rgb("#eef5f4")
#set document(title: "TicTac-RoberToe · Code-Architektur", author: ("Kai Lauber", "Fabian Josef Arnold"))
#set text(font: ("Lato", "Libertinus Serif"), lang: "de", region: "CH", size: 11.2pt, fill: ink, hyphenate: false)
#set par(leading: 0.68em, spacing: 1.26em)
#set page(paper: "a4", margin: (x: 21mm, top: 24mm, bottom: 23mm),
  header: [#set text(size: 9pt, fill: muted)
    *HSLU* #h(6pt) Human-Robot Interaction #h(1fr) HS 2026 #h(6pt) Gruppe 5
    #v(5pt)#line(length: 100%, stroke: 0.55pt + rule)],
  footer: context [#set text(size: 9pt, fill: muted)
    #line(length: 100%, stroke: 0.55pt + rule)#v(4pt)
    TicTac-RoberToe #h(6pt) Code-Architektur #h(1fr) 17. Dezember 2026 #h(14pt) *#counter(page).display("1 / 1", both: true)*])
#show heading.where(level: 1): set text(size: 25pt, weight: "bold")
#show heading.where(level: 1): set block(above: 10pt, below: 15pt)
#show heading.where(level: 2): set text(size: 14pt, weight: "bold")
#show heading.where(level: 2): set block(above: 24pt, below: 12pt)
#show raw: set text(size: 0.94em, fill: accent)
#let lead(body) = block(above: 15pt, below: 22pt)[#set par(leading: 0.64em);#text(13pt, fill: muted, body)]
#let rows(widths, heads, ..cells) = block(width: 100%, above: 13pt, below: 13pt)[
  #set text(size: 10.5pt)
  #set par(leading: 0.48em)
  #table(columns: widths, inset: (left: 0pt, right: 8pt, y: 7pt),
    stroke: (x, y) => (bottom: if y == 0 { 0.9pt + accent } else { 0.45pt + rule }),
    table.header(..heads.map(h => text(weight: "bold", fill: accent, h))), ..cells.pos())]
#let node(name, detail) = block(width: 100%, height: 68pt, fill: pale, radius: 4pt)[
  #align(center + horizon)[#text(11pt, weight: "bold", fill: accent, name)#v(5pt)#text(9.5pt, detail)]]
#let channel(command, feedback) = grid(columns: (100%,), align: center, row-gutter: 4pt,
  text(9pt, weight: "bold", fill: accent, command),
  image(bytes("<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 90 24'><path fill='#00665f' d='M2 4H80V1L88 5 80 9V6H2Z'/><path fill='#435a68' d='M88 18H10V15L2 19 10 23V20H88Z'/></svg>"), format: "svg", width: 100%),
  text(9pt, fill: muted, feedback))
#let arrow = align(center + horizon, text(16pt, fill: accent)[→])

#lead[Diese Dokumentation ergänzt die Präsentation unseres Semesterprojekts im Modul Human-Robot Interaction (HRI) an der Hochschule Luzern. Am Beispiel einer Partie Tic-Tac-Toe zeigt sie, wie Roberto Spielzüge erkennt, auf sein Gegenüber reagiert und seine Würfel setzt. \ Code: #link("https://github.com/kailauber/tictactoe-roberto")[github.com/kailauber/tictactoe-roberto]]

= 1. Logische Verteilung
`infra/game/roberto_runner.py` startet über `cli.main()` das Spiel oder die Simulation.

#rows((30%, 70%), ([Baustein], [Aufgabe und Schnittstelle]),
  [*Wahrnehmung* \ vision_state.py], [#raw("BoardVision") ermittelt die Brettbelegung aus dem Kamerabild und meldet, ob sie stabil ist und welche Vorratsfelder frei sind.],
  [*Spielzustand* \ roberto_game.py], [#raw("RobertoGame") verwaltet Brett, Zugrecht und geplanten Zug. Es verarbeitet Ereignisse ohne direkten Gerätezugriff.],
  [*Regeln* \ core/], [#raw("game.py") wählt den Zug, `place.py` plant die Bewegung und `urscript.py` prüft das Programm. Alle drei kommen mit der Standardbibliothek von Python aus.],
  [*Ablauf* \ runner.py], [#raw("Runner") führt Aktionen aus. Er leitet `Say` an die Sprachausgabe und `Place` nach der Freigabe an den Arm weiter.],
  [*Arm* \ arm.py], [#raw("UrArm") setzt eine Feldnummer in eine Folge von Bewegungen und Greiferbefehlen um. Das Ergebnis kommt als `ArmResult` zurück.])

== Ein Spielzustand trotz paralleler Arbeit
Nur der Hauptthread verändert den Spielzustand. Die Kamera liefert Bilder mit Zeitstempel. Der Webserver reiht Befehle ein. Arm und Sprachmodell liefern Ergebnisse über getrennte Warteschlangen. So kann der Hauptthread auch während der Fahrt ein «stop» verarbeiten.

`cli._run()` ruft `Runner.step()` möglichst alle 200~ms auf. Zuerst verarbeitet der Runner Webbefehle, Modellantworten und Armergebnisse. Dann prüft er Brett und Bewegungsfreigabe, verarbeitet Personensignale und aktualisiert die Anzeige. Ein Halt über SSH kann den nächsten Durchlauf verzögern.

== Vom Spielende zur nächsten Runde
Ein Sieg oder Remis beendet die Runde (`over`). Roberto zählt die Ergebnisse pro Sitzung und im Spielerprofil. Bei einem Spielerwechsel beginnt die Sitzungsbilanz bei null. Den Gesamtstand kann Roberto anhand des Namens aus dem letzten Profil laden.

Auf «New Game» räumt Roberto seine Würfel zurück. Er prüft im selben Bild, ob der Würfel noch da und sein Ziel frei ist. Der Mensch entfernt die roten Würfel. Die neue Runde beginnt erst bei leerem Brett und genügend Vorrat. Roberto braucht vier schwarze Würfel, wenn der Mensch beginnt, sonst fünf.

Bei `Ctrl+C` fordert der Runner für laufende Bewegungen einen Halt an und beendet Kameraerfassung, Sprachausgabe und Webserver.

#pagebreak()
= 2. Physische Verteilung
#lead[Der Mensch setzt rote Würfel (X), Roberto schwarze (O). Der Mac erkennt den Zug und plant die Antwort. Der Controller regelt die Bewegung des Arms.]

== Vom Spielbrett zum Roboter
#grid(columns: (1fr, 91pt, 1fr, 91pt, 1fr), gutter: 3pt, align: center + horizon,
  node[MacBook][Bildauswertung\ und Spielplanung],
  channel[Auftrag per SSH][Auftragsergebnis],
  node[Labor-PC (NUC)][Verbindung zum\ Controller],
  channel[URScript][Gelenkstellungen],
  node[UR3e-Controller][Regelung mit\ 500 Hz])

Die Intel RealSense D435 liefert dem Mac über USB ein Farbbild des Bretts. Die Laptopkamera erfasst Gesicht und Hände der spielenden Person. So kann Roberto auf ein Lächeln reagieren, während die Brettkamera prüft, ob das Zielfeld frei ist.

Das Konferenzmikrofon erfasst Sprache. Auf dem Laptop zeigt die Spielansicht eine Wellenform. Die Bedienperson sieht unter `/operator` zusätzlich Kamerabild, Brettzustand und Dialog. Der Webserver und die lokalen Sprachdienste laufen auf dem Mac.

== Warum der Regelkreis am Roboter bleibt
Für den Hin- und Rückweg zwischen Mac und Labor-PC haben wir über WLAN 70–115~ms gemessen. Der geprüfte Treiber für das Robot Operating System (ROS) benötigt bei 500~Hz alle 2~ms ein Update. Deshalb läuft die Demo ohne ROS.

Der Mac sendet für jeden Bewegungsabschnitt ein geprüftes Programm per SSH an den Labor-PC. Dieser überträgt es per Ethernet an den Controller (Port~30002), liest die Gelenkstellungen zurück (Port~30003) und meldet dem Mac das Ergebnis. Den Zweifingergreifer Robotiq 2F-85 steuert er separat über Port~63352 an.

Damit beeinflusst ein langsames WLAN, *wann* der nächste Abschnitt beginnt. Die Regelung einer bereits gestarteten Bewegung bleibt beim Controller. Ein per Software ausgelöster Halt muss allerdings ebenfalls den Netzwerkweg zurücklegen.

== Wie Kamera und Arm dasselbe Feld finden
Die Felder sind ab der linken oberen Ecke zeilenweise von 0 bis 8 nummeriert. Aus den eingemessenen Feldern 0, 2 und 6 berechnet der Mac die Brettmitte und die Achsen relativ zum Arm. Die Kamera misst über vier ArUco-Marken, wie weit sich das Blatt seither bewegt hat.

Ohne gespeicherte Referenz übernimmt die Software die erste beobachtete Lage als Nullpunkt. Die Bedienperson muss das Blatt deshalb vor dem ersten Start an der eingemessenen Stelle ausrichten. Verschiebt sich später die Kamera statt des Bretts, kann die Software beides verwechseln. Dann muss die Bedienperson die Referenz neu bestimmen.

#pagebreak()
= 3. Programmablauf und Algorithmen
#lead[Wir spielen auf der Stufe «hard». Der erste rote Würfel liegt links oben. Warum antwortet Roberto in der Mitte, und wann gilt sein Zug als gespielt?]

#let board(marks) = table(columns: (23pt,) * 3, rows: (22pt,) * 3, align: center + horizon,
  stroke: 0.55pt + rule, inset: 0pt, ..marks.map(m => text(size: if m == "X" or m == "O" { 14pt } else { 10pt },
    fill: if m == "X" { rgb("#ac3435") } else if m == "O" { ink } else { muted }, weight: "bold", m)))
#grid(columns: (1fr, 18pt, 1fr, 18pt, 1fr), align: center + horizon, row-gutter: 7pt,
  board(("X", "", "", "", "", "", "", "", "")), arrow,
  board(("X", "−4", "−4", "−4", "0", "−4", "−4", "−4", "−4")), arrow,
  board(("X", "", "", "", "O", "", "", "", "")),
  text(10pt)[Mensch: X auf Feld 0], [], text(10pt)[Bewertung aus Sicht von O], [], text(10pt)[Roberto: O auf Feld 4])

== Brett und Beobachtung abgleichen
Vor dem ersten Zug prüft der Runner das Brett und die fünf Vorratsfelder. Verschiebt sich das Blatt, wartet Roberto, bis es wieder stillliegt. Bei ruhendem Arm und unveränderter Belegung kann er die Zielpunkte nachführen. In der Demo sind höchstens 100~mm Versatz und 3° Drehung erlaubt. Bleibt ein Ziel ausser Reichweite, lehnt er die neue Lage ab.

Wegen des schrägen Blickwinkels prüft die Software zwei Ebenen: das Papier und die Würfeloberseite 40~mm darüber. Deren Farbe unterscheidet X von O. Eine erkannte Würfelmarke hat Vorrang vor der Farbe. Ist beides unklar, bleibt das bisherige Zeichen erhalten. Ein neu belegtes Feld erhält dann das Zeichen der Seite am Zug.

Bei stabiler Belegung vergleicht `core/board_diff.py` das Brett mit dem Spielstand. Ein neues X zählt im Zug des Menschen. Bei zwei neuen X wartet Roberto auf eine Korrektur.

== Die Antwort berechnen
Minimax spielt für jedes freie Feld alle Fortsetzungen durch. Roberto maximiert die Bewertung, sein Gegenüber minimiert sie. Ein Sieg nach #emph[d] einzelnen Zügen zählt #emph[10 − d], eine Niederlage #emph[d − 10], ein Remis null. Nur die Mitte sichert hier ein Remis. Bei jeder anderen Antwort kann X nach sechs Zügen ab der gezeigten Ausgangslage gewinnen (6 − 10 = −4).

Auf «hard» entscheidet immer Minimax. Auf «normal» wählt Roberto stattdessen mit 50~% Wahrscheinlichkeit ein zufälliges freies Feld, auf «easy» mit 80~%.

== Den Würfel setzen und den Zug verbuchen
Roberto merkt Feld 4 vor, bis Brett und Spielstand übereinstimmen, ein Würfel bereitsteht und der Runner die Bewegung freigibt. Dann löst die Aktion `Place(4)` die Fahrt aus. Der Arm holt einen schwarzen Würfel vom Vorratsfeld und setzt ihn in die Mitte.

Über `on_arm_done()` erhält das Spiel die Erfolgsmeldung und trägt O ein. Fehlt nur dieses O im Bild, wartet es auf weitere Beobachtungen. Zeigt ein stabiles Bild nach mindestens vier Sekunden noch dieselbe Abweichung, vertraut die Software der Platzierung.

Scheitert der Rückweg nach dem Loslassen, bleibt Feld 4 ebenfalls belegt. Nach dem Zurücksetzen prüft das Spiel, wer am Zug ist. Roberto legt keinen zweiten Würfel auf Feld 4.

#pagebreak()
= 4. Kommunikation und externe Lösungen
#lead[«Stop» muss auch dann wirken können, wenn das Sprachmodell gerade eine andere Frage beantwortet. Befehle und freie Gespräche nehmen deshalb unterschiedliche Wege durch das System.]

== Vom Mikrofon zum Spiel
Der Browser sendet die Aufnahme an `/voice` und den erkannten Text über den WebSocket an den Runner. Solange Roberto spricht, pausiert das Mikrofon. Das verhindert Echos, macht aber auch ein gesprochenes «stop» in dieser Zeit unzuverlässig.

*Befehl.* Der Webserver priorisiert Halt und Zurücksetzen. `on_voice()` erkennt «stop» während der Fahrt auch mitten im Satz. «Wait» gilt nur als Aufforderung: «I can’t wait to win» unterbricht das Spiel nicht.

*Gespräch.* Für eine offene Frage erzeugt das Spiel eine `Chat`-Aktion mit dem aktuellen Spielstand. Der Runner fragt das Modell im Hintergrund an und prüft die Antwort vor dem Sprechen. Schlägt das Modell ein bereits belegtes Feld vor, verwirft er die Antwort.

#rows((32%, 68%), ([Externe Lösung], [Einsatz im Spiel]),
  [*FastAPI und Uvicorn*], [Liefern beide Webseiten aus. Der WebSocket überträgt Befehle und Spielzustand, ein separater Bildstrom zeigt das Brett.],
  [*OpenCV mit ArUco*], [Erkennt die Brettmarken und ordnet Bildpunkte über eine perspektivische Transformation den Spielfeldern zu.],
  [*YuNet und FER+*], [YuNet lokalisiert Gesichter im Bild der Laptopkamera. FER+ klassifiziert den Gesichtsausdruck.],
  [*MediaPipe*], [Erkennt Handzeichen wie den erhobenen Daumen oder die offene Handfläche. Fällt die Laptopkamera aus, fehlen diese Signale.],
  [*whisper.cpp*], [Wandelt Sprache lokal in Text um. Alternativ läuft Whisper im Python-Prozess. Die Erkennung im Browser kann Audio an einen externen Dienst senden.],
  [*Ollama und Qwen2.5*], [Für Antworten hat das lokale Modell 3,5~s Zeit, für Reaktionen 2,5~s. Bei einem Ausfall stehen feste Sätze bereit.],
  [*Kokoro*], [Erzeugt die Stimme lokal. Alternativ spricht macOS oder der Browser. Manche Browserstimmen nutzen externe Dienste.])

== Was ein Lächeln bedeutet
Ein Lächeln ist ein sichtbarer Ausdruck. Wie sich die Person fühlt, lässt sich daraus nicht sicher ableiten. Hat sie gerade Robertos Sieg verhindert, kann er das Lächeln auf diesen Zug beziehen. Das Modell darf eine Geste vorschlagen. Die Spiellogik prüft, ob sie bekannt und gerade zulässig ist. Das Modell bestimmt weder die in `core/emote.py` festgelegte Bewegung noch den Spielzug.

#pagebreak()
= 5. Betriebsgrenzen und Nachweise
#lead[Ein Softwarehalt ersetzt weder den Schutzstopp des UR3e noch die Aufsicht am Not-Halt. Die Software ist nicht sicherheitszertifiziert.]

== Vor und während der Bewegung
Eine Person muss am Not-Halt stehen. Das Startskript übergibt die Bestätigung automatisch. Es kann nicht prüfen, ob die Person tatsächlich dort steht.

Vor dem Versand prüft die Software Arbeitsraum, Gelenkwege und Geschwindigkeit im erzeugten URScript. Bleibt ein gültiges Brettbild länger als 0,5~s aus, sperrt sie neue Bewegungen und fordert bei laufender Bewegung einen Halt an.

Beim Setzen und Aufräumen vergleicht der Runner in der Demo die aktuelle mit der letzten stabilen Belegung. Er blendet die erwartete Armspur aus. So vermeidet er Fehlalarme durch den Greifer, kann dort aber eine Hand übersehen. Änderungen ausserhalb der Spur oder eine offene Handfläche vor der Laptopkamera können einen Halt auslösen.

Der Mac fordert den Halt über eine eigene SSH-Verbindung an. Der NUC setzt die Sperre und sendet `stopj` an den Controller. Ohne Bestätigung fordert Roberto zum Not-Halt auf. Mit «continue» kann der Runner nur seine eigene Sperre lösen. Verliert der NUC die Rückmeldung des Controllers, löst er selbst einen Halt aus. Diese Sperre bleibt bei «continue» bestehen.

== Wie lange dauerte das Anhalten?
Am 9. Dezember haben wir fünfmal gemessen, wie lange der Arm zum Anhalten braucht. Die Messung begann mit der Sperre auf dem NUC und endete, sobald alle Gelenke unter 1~°/s lagen. Erkennung und WLAN-Übertragung lagen davor. Bei voller Geschwindigkeit haben wir nicht gemessen.

#rows((46%, 18%, 18%, 18%), ([Messgrösse], [Minimum], [Median], [Maximum]),
  [Bis zum Beginn der Verzögerung], [7,4 ms], [10,9 ms], [129,8 ms],
  [Bis zum Stillstand], [274,9 ms], [284,7 ms], [374,8 ms],
  [Weg der Werkzeugspitze], [5,2 mm], [6,8 mm], [33,3 mm])

== Schlusswort
Für uns war es eine bereichernde Erfahrung, aus einer ersten Idee einen Spielpartner zu entwickeln, dem wir am Ende selbst am Brett gegenübersassen. Besonders in Erinnerung bleibt uns, wie viel schon eine kleine Geste oder eine kurze Pause im Spiel mit Roberto ausmachen kann.

Wir danken Florian Herzog herzlich für seine Betreuung, seine Rückmeldungen und die Zeit, die er sich für unsere Fragen genommen hat. Der Hochschule Luzern danken wir für den Zugang zum Robotiklabor und die Bereitstellung der Hardware. So konnten wir unsere Ideen direkt am UR3e ausprobieren.
