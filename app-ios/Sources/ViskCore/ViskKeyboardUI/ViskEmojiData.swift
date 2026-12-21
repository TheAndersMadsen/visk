import Foundation

// Emoji lists from EmojiKit, as bundled in KeyboardKit 9.9.2.
// MIT License, Copyright (c) 2016-2025 Daniel Saidi. https://github.com/KeyboardKit/KeyboardKit

/// Emoji grouped like the stock emoji keyboard.
public enum ViskEmojiCategory: Int, CaseIterable, Sendable {
    case recent
    case smileysAndPeople
    case animalsAndNature
    case foodAndDrink
    case activity
    case travelAndPlaces
    case objects
    case symbols
    case flags

    public var symbolName: String {
        switch self {
        case .recent: return "clock"
        case .smileysAndPeople: return "face.smiling"
        case .animalsAndNature: return "pawprint"
        case .foodAndDrink: return "fork.knife"
        case .activity: return "soccerball"
        case .travelAndPlaces: return "car"
        case .objects: return "lightbulb"
        case .symbols: return "heart"
        case .flags: return "flag"
        }
    }

    public func title(danish: Bool) -> String {
        switch self {
        case .recent: return danish ? "OFTE BRUGT" : "FREQUENTLY USED"
        case .smileysAndPeople: return danish ? "SMILEYS OG PERSONER" : "SMILEYS & PEOPLE"
        case .animalsAndNature: return danish ? "DYR OG NATUR" : "ANIMALS & NATURE"
        case .foodAndDrink: return danish ? "MAD OG DRIKKE" : "FOOD & DRINK"
        case .activity: return danish ? "AKTIVITET" : "ACTIVITY"
        case .travelAndPlaces: return danish ? "REJSER OG STEDER" : "TRAVEL & PLACES"
        case .objects: return danish ? "GENSTANDE" : "OBJECTS"
        case .symbols: return danish ? "SYMBOLER" : "SYMBOLS"
        case .flags: return danish ? "FLAG" : "FLAGS"
        }
    }

    /// Emoji in this category (the recent list is kept per user).
    public var emojis: [String] {
        switch self {
        case .recent: return []
        case .smileysAndPeople: return Self.split(Self.smileysAndPeopleChars)
        case .animalsAndNature: return Self.split(Self.animalsAndNatureChars)
        case .foodAndDrink: return Self.split(Self.foodAndDrinkChars)
        case .activity: return Self.split(Self.activityChars)
        case .travelAndPlaces: return Self.split(Self.travelAndPlacesChars)
        case .objects: return Self.split(Self.objectsChars)
        case .symbols: return Self.split(Self.symbolsChars)
        case .flags: return Self.split(Self.flagsChars)
        }
    }

    private static func split(_ raw: String) -> [String] {
        raw.compactMap { $0.isNewline ? nil : String($0) }
    }

    private static let smileysAndPeopleChars = """
😀😃😄😁😆🥹😅😂🤣🥲
☺️😊😇🙂🙃😉😌😍🥰😘
😗😙😚😋😛😝😜🤪🤨🧐
🤓😎🥸🤩🥳🙂‍↕️😏😒🙂‍↔️😞
😔😟😕🙁☹️😣😖😫😩🥺
😢😭😤😠😡🤬🤯😳🥵🥶
😶‍🌫️😱😨😰😥😓🤗🤔🫣🤭
🫢🫡🤫🫠🤥😶🫥😐🫤😑
🫨😬🙄😯😦😧😮😲🥱🫩
😴🤤😪😮‍💨😵😵‍💫🤐🥴🤢🤮
🤧😷🤒🤕🤑🤠😈👿👹👺
🤡💩👻💀☠️👽👾🤖🎃😺
😸😹😻😼😽🙀😿😾🫶🤲
👐🙌👏🤝👍👎👊✊🤛🤜
🫷🫸🤞✌️🫰🤟🤘👌🤌🤏
🫳🫴👈👉👆👇☝️✋🤚🖐
🖖👋🤙🫲🫱💪🦾🖕✍️🙏
🫵🦶🦵🦿💄💋👄🫦🦷👅
👂🦻👃🫆👣👁👀🫀🫁🧠
🗣👤👥🫂👶👧🧒👦👩🧑
👨👩‍🦱🧑‍🦱👨‍🦱👩‍🦰🧑‍🦰👨‍🦰👱‍♀️👱👱‍♂️
👩‍🦳🧑‍🦳👨‍🦳👩‍🦲🧑‍🦲👨‍🦲🧔‍♀️🧔🧔‍♂️👵
🧓👴👲👳‍♀️👳👳‍♂️🧕👮‍♀️👮👮‍♂️
👷‍♀️👷👷‍♂️💂‍♀️💂💂‍♂️🕵️‍♀️🕵️🕵️‍♂️👩‍⚕️
🧑‍⚕️👨‍⚕️👩‍🌾🧑‍🌾👨‍🌾👩‍🍳🧑‍🍳👨‍🍳👩‍🎓🧑‍🎓
👨‍🎓👩‍🎤🧑‍🎤👨‍🎤👩‍🏫🧑‍🏫👨‍🏫👩‍🏭🧑‍🏭👨‍🏭
👩‍💻🧑‍💻👨‍💻👩‍💼🧑‍💼👨‍💼👩‍🔧🧑‍🔧👨‍🔧👩‍🔬
🧑‍🔬👨‍🔬👩‍🎨🧑‍🎨👨‍🎨👩‍🚒🧑‍🚒👨‍🚒👩‍✈️🧑‍✈️
👨‍✈️👩‍🚀🧑‍🚀👨‍🚀👩‍⚖️🧑‍⚖️👨‍⚖️👰‍♀️👰👰‍♂️
🤵‍♀️🤵🤵‍♂️👸🫅🤴🥷🦸‍♀️🦸🦸‍♂️
🦹‍♀️🦹🦹‍♂️🤶🧑‍🎄🎅🧙‍♀️🧙🧙‍♂️🧝‍♀️
🧝🧝‍♂️🧌🧛‍♀️🧛🧛‍♂️🧟‍♀️🧟🧟‍♂️🧞‍♀️
🧞🧞‍♂️🧜‍♀️🧜🧜‍♂️🧚‍♀️🧚🧚‍♂️👼🤰
🫄🫃🤱👩‍🍼🧑‍🍼👨‍🍼🙇‍♀️🙇🙇‍♂️💁‍♀️
💁💁‍♂️🙅‍♀️🙅🙅‍♂️🙆‍♀️🙆🙆‍♂️🙋‍♀️🙋
🙋‍♂️🧏‍♀️🧏🧏‍♂️🤦‍♀️🤦🤦‍♂️🤷‍♀️🤷🤷‍♂️
🙎‍♀️🙎🙎‍♂️🙍‍♀️🙍🙍‍♂️💇‍♀️💇💇‍♂️💆‍♀️
💆💆‍♂️🧖‍♀️🧖🧖‍♂️💅🤳💃🕺👯‍♀️
👯👯‍♂️🕴👩‍🦽🧑‍🦽👨‍🦽👩‍🦽‍➡️🧑‍🦽‍➡️👨‍🦽‍➡️👩‍🦼
🧑‍🦼👨‍🦼👩‍🦼‍➡️🧑‍🦼‍➡️👨‍🦼‍➡️🚶‍♀️🚶🚶‍♂️🚶‍♀️‍➡️🚶‍➡️
🚶‍♂️‍➡️👩‍🦯🧑‍🦯👨‍🦯👩‍🦯‍➡️🧑‍🦯‍➡️👨‍🦯‍➡️🧎‍♀️🧎🧎‍♂️
🧎‍♀️‍➡️🧎‍➡️🧎‍♂️‍➡️🏃‍♀️🏃🏃‍♂️🏃‍♀️‍➡️🏃‍➡️🏃‍♂️‍➡️🧍‍♀️
🧍🧍‍♂️👫👭👬👩‍❤️‍👨👩‍❤️‍👩💑👨‍❤️‍👨👩‍❤️‍💋‍👨
👩‍❤️‍💋‍👩💏👨‍❤️‍💋‍👨🪢🧶🧵🪡🧥🥼🦺
👚👕👖🩲🩳👔👗👙🩱👘
🥻🩴🥿👠👡👢👞👟🥾🧦
🧤🧣🎩🧢👒🎓⛑️🪖👑💍
👝👛👜💼🎒🧳👓🕶🥽🌂
"""

    private static let animalsAndNatureChars = """
🐶🐱🐭🐹🐰🦊🐻🐼🐻‍❄️🐨
🐯🦁🐮🐷🐽🐸🐵🙈🙉🙊
🐒🐔🐧🐦🐤🐣🐥🪿🦆🐦‍⬛
🦅🦉🦇🐺🐗🐴🦄🫎🐝🪱
🐛🦋🐌🐞🐜🪰🪲🪳🦟🦗
🕷🕸🦂🐢🐍🦎🦖🦕🐙🦑
🪼🦐🦞🦀🐡🐠🐟🐬🐳🐋
🦈🦭🐊🐅🐆🦓🦍🦧🦣🐘
🦛🦏🐪🐫🦒🦘🦬🐃🐂🫏
🐄🐎🐖🐏🐑🦙🐐🦌🐕🐩
🦮🐕‍🦺🐈🐈‍⬛🪶🪽🐓🦃🦤🦚
🦜🦢🦩🕊🐇🦝🦨🦡🦫🦦
🦥🐁🐀🐿🦔🐾🐉🐲🐦‍🔥🌵
🎄🌲🌳🌴🪾🪵🌱🌿☘️🍀
🎍🪴🎋🍃🍂🍁🪺🪹🍄🍄‍🟫
🐚🪸🪨🌾💐🌷🌹🥀🪻🪷
🌺🌸🌼🌻🌞🌝🌛🌜🌚🌕
🌖🌗🌘🌑🌒🌓🌔🌙🌎🌍
🌏🪐💫⭐️🌟✨⚡️☄️💥🔥
🌪🌈☀️🌤⛅️🌥☁️🌦🌧⛈
🌩🌨❄️☃️⛄️🌬💨💧💦🫧
☔️☂️🌊🌫
"""

    private static let foodAndDrinkChars = """
🍏🍎🍐🍊🍋🍋‍🟩🍌🍉🍇🍓
🫐🍈🍒🍑🥭🍍🥥🥝🍅🍆
🥑🫛🥦🥬🥒🌶🫑🌽🥕🫒
🧄🧅🥔🫜🍠🫚🥐🥯🍞🥖
🥨🧀🥚🍳🧈🥞🧇🥓🥩🍗
🍖🦴🌭🍔🍟🍕🫓🥪🥙🧆
🌮🌯🫔🥗🥘🫕🥫🫙🍝🍜
🍲🍛🍣🍱🥟🦪🍤🍙🍚🍘
🍥🥠🥮🍢🍡🍧🍨🍦🥧🧁
🍰🎂🍮🍭🍬🍫🍿🍩🍪🌰
🥜🫘🍯🥛🫗🍼🫖☕️🍵🧃
🥤🧋🍶🍺🍻🥂🍷🥃🍸🍹
🧉🍾🧊🥄🍴🍽🥣🥡🥢🧂
"""

    private static let activityChars = """
⚽️🏀🏈⚾️🥎🎾🏐🏉🥏🎱
🪀🏓🏸🏒🏑🥍🏏🪃🥅⛳️
🪁🛝🏹🎣🤿🥊🥋🎽🛹🛼
🛷⛸️🥌🎿⛷️🏂🪂🏋️‍♀️🏋️🏋️‍♂️
🤼‍♀️🤼🤼‍♂️🤸‍♀️🤸🤸‍♂️⛹️‍♀️⛹️⛹️‍♂️🤺
🤾‍♀️🤾🤾‍♂️🏌️‍♀️🏌️🏌️‍♂️🏇🧘‍♀️🧘🧘‍♂️
🏄‍♀️🏄🏄‍♂️🏊‍♀️🏊🏊‍♂️🤽‍♀️🤽🤽‍♂️🚣‍♀️
🚣🚣‍♂️🧗‍♀️🧗🏻🧗‍♂️🚵‍♀️🚵🚵‍♂️🚴‍♀️🚴
🚴‍♂️🏆🥇🥈🥉🏅🎖🏵🎗🎫
🎟🎪🤹‍♀️🤹🤹‍♂️🎭🩰🎨🫟🎬
🎤🎧🎼🎹🪇🥁🪘🎷🎺🪗
🎸🪕🪉🎻🪈🎲♟️🎯🎳🎮
🎰🧩
"""

    private static let travelAndPlacesChars = """
🚗🚕🚙🚌🚎🏎🚓🚑🚒🚐
🛻🚚🚛🚜🦯🦽🦼🩼🛴🚲
🛵🏍🛺🛞🚨🚔🚍🚘🚖🚡
🚠🚟🚃🚋🚞🚝🚄🚅🚈🚂
🚆🚇🚊🚉✈️🛫🛬🛩💺🛰
🚀🛸🚁🛶⛵️🚤🛥🛳⛴🚢
🛟⚓️🪝⛽️🚧🚦🚥🚏🗺🗿
🗽🗼🏰🏯🏟🎡🎢🎠⛲️⛱
🏖🏝🏜🌋⛰🏔🗻🏕⛺️🛖
🏠🏡🏘🏚🏗🏭🏢🏬🏣🏤
🏥🏦🏨🏪🏫🏩💒🏛⛪️🕌
🕍🛕🕋⛩🛤🛣🗾🎑🏞🌅
🌄🌠🎇🎆🌇🌆🏙🌃🌌🌉
🌁
"""

    private static let objectsChars = """
⌚️📱📲💻⌨️🖥🖨🖱🖲🕹
🗜💽💾💿📀📼📷📸📹🎥
📽🎞📞☎️📟📠📺📻🎙🎚
🎛🧭⏱⏲⏰🕰⌛️⏳📡🔋
🪫🔌💡🔦🕯🪔🧯🛢💸💵
💴💶💷🪙💰💳🪪💎⚖️🪜
🧰🪛🔧🔨⚒️🛠⛏🪏🪚🔩
⚙️🪤🧱⛓️⛓️‍💥🧲🔫💣🧨🪓
🔪🗡⚔️🛡🚬⚰️🪦⚱️🏺🔮
📿🧿🪬💈⚗️🔭🔬🕳🩻🩹
🩺💊💉🩸🧬🦠🧫🧪🌡🧹
🪠🧺🧻🚽🚰🚿🛁🛀🧼🪥
🪒🪮🧽🪣🧴🛎🔑🗝🚪🪑
🛋🛏🛌🧸🪆🖼🪞🪟🛍🛒
🎁🎈🎏🎀🪄🪅🎊🎉🎎🪭
🏮🎐🪩🧧✉️📩📨📧💌📥
📤📦🏷🪧📪📫📬📭📮📯
📜📃📄📑🧾📊📈📉🗒🗓
📆📅🗑📇🗃🗳🗄📋📁📂
🗂🗞📰📓📔📒📕📗📘📙
📚📖🔖🧷🔗📎🖇📐📏🧮
📌📍✂️🖊🖋✒️🖌🖍📝✏️
🔍🔎🔏🔐🔒🔓
"""

    private static let symbolsChars = """
🩷❤️🧡💛💚🩵💙💜🖤🩶
🤍🤎💔❤️‍🔥❤️‍🩹❣️💕💞💓💗
💖💘💝💟☮️✝️☪️🕉☸️🪯
✡️🔯🕎☯️☦️🛐⛎♈️♉️♊️
♋️♌️♍️♎️♏️♐️♑️♒️♓️🆔
⚛️🉑☢️☣️📴📳🈶🈚️🈸🈺
🈷️✴️🆚💮🉐㊙️㊗️🈴🈵🈹
🈲🅰️🅱️🆎🆑🅾️🆘❌⭕️🛑
⛔️📛🚫💯💢♨️🚷🚯🚳🚱
🔞📵🚭❗️❕❓❔‼️⁉️🔅
🔆〽️⚠️🚸🔱⚜️🔰♻️✅🈯️
💹❇️✳️❎🌐💠Ⓜ️🌀💤🏧
🚾♿️🅿️🛗🈳🈂️🛂🛃🛄🛅
🛜🚹🚺🚼🧑‍🧑‍🧒🧑‍🧒‍🧒🧑‍🧒🧑‍🧑‍🧒‍🧒⚧️🚻
🚮🎦📶🈁🔣ℹ️🔤🔡🔠🆖
🆗🆙🆒🆕🆓0️⃣1️⃣2️⃣3️⃣4️⃣
5️⃣6️⃣7️⃣8️⃣9️⃣🔟🔢#️⃣*️⃣⏏️
▶️⏸️⏯️⏹️⏺️⏭️⏮️⏩️⏪️⏫️
⏬️◀️🔼🔽➡️⬅️⬆️⬇️↗️↘️
↙️↖️↕️↔️↪️↩️⤴️⤵️🔀🔁
🔂🔄🔃🎵🎶➕➖➗✖️🟰
♾️💲💱™️©️®️👁‍🗨🔚🔙🔛
🔝🔜〰️➰➿✔️☑️🔘🔴🟠
🟡🟢🔵🟣⚫️⚪️🟤🔺🔻🔸
🔹🔶🔷🔳🔲▪️▫️◾️◽️◼️
◻️🟥🟧🟨🟩🟦🟪⬛️⬜️🟫
🔈🔇🔉🔊🔔🔕📣📢💬💭
🗯♠️♣️♥️♦️🃏🎴🀄️🕐🕑
🕒🕓🕔🕕🕖🕗🕘🕙🕚🕛
🕜🕝🕞🕟🕠🕡🕢🕣🕤🕥
🕦🕧
"""

    private static let flagsChars = """
🏳️🏴🏴‍☠️🏁🚩🏳️‍🌈🏳️‍⚧️🇺🇳🇦🇫🇦🇱
🇩🇿🇻🇮🇦🇸🇦🇩🇦🇴🇦🇮🇦🇶🇦🇬🇦🇷🇦🇲
🇦🇼🇦🇺🇦🇿🇧🇸🇧🇭🇧🇩🇧🇧🇧🇪🇧🇿🇧🇯
🇧🇲🇧🇹🇧🇴🇧🇦🇧🇼🇧🇷🇻🇬🇧🇳🇧🇬🇧🇫
🇧🇮🇰🇾🇨🇫🇮🇴🇨🇱🇨🇴🇨🇰🇨🇷🇨🇼🇨🇾
🇨🇮🇩🇰🇩🇯🇩🇲🇩🇴🇪🇨🇪🇬🇬🇶🇸🇻🇪🇷
🇪🇪🇪🇹🇪🇺🇫🇰🇫🇯🇵🇭🇫🇮🇫🇷🇬🇫🇵🇫
🇹🇫🇫🇴🇦🇪🇬🇦🇬🇲🇬🇪🇬🇭🇬🇮🇬🇷🇬🇩
🇬🇱🇬🇵🇬🇺🇬🇹🇬🇬🇬🇳🇬🇼🇬🇾🇭🇹🇭🇳
🇭🇰🇮🇳🇮🇩🇮🇶🇮🇷🇮🇪🇮🇸🇮🇲🇮🇱🇮🇹
🇯🇲🇯🇵🎌🇾🇪🇯🇪🇯🇴🇨🇽🇰🇭🇨🇲🇨🇦
🇮🇨🇨🇻🇧🇶🇰🇿🇰🇪🇨🇳🇰🇬🇰🇮🇨🇨🇰🇲
🇨🇬🇨🇩🇽🇰🇭🇷🇨🇺🇰🇼🇱🇦🇱🇸🇱🇻🇱🇧
🇱🇷🇱🇾🇱🇮🇱🇹🇱🇺🇲🇴🇲🇬🇲🇼🇲🇾🇲🇻
🇲🇱🇲🇹🇲🇦🇲🇭🇲🇶🇲🇷🇲🇺🇾🇹🇲🇽🇫🇲
🇲🇿🇲🇩🇲🇨🇲🇳🇲🇪🇲🇸🇲🇲🇳🇦🇳🇷🇳🇱
🇳🇵🇳🇮🇳🇪🇳🇬🇳🇺🇰🇵🇲🇰🇲🇵🇳🇫🇳🇴
🇳🇨🇳🇿🇴🇲🇵🇰🇵🇼🇵🇸🇵🇦🇵🇬🇵🇾🇵🇪
🇵🇳🇵🇱🇵🇹🇵🇷🇶🇦🇷🇪🇷🇴🇷🇼🇷🇺🇧🇱
🇸🇭🇰🇳🇱🇨🇵🇲🇻🇨🇸🇧🇼🇸🇸🇲🇸🇹🇨🇶
🇸🇦🇨🇭🇸🇳🇷🇸🇸🇨🇸🇱🇸🇬🇸🇽🇸🇰🇸🇮
🇸🇴🇪🇸🇱🇰🇬🇧🏴󠁧󠁢󠁥󠁮󠁧󠁿🏴󠁧󠁢󠁳󠁣󠁴󠁿🏴󠁧󠁢󠁷󠁬󠁳󠁿🇸🇩🇸🇷🇸🇪
🇸🇿🇿🇦🇬🇸🇰🇷🇸🇸🇸🇾🇹🇯🇹🇼🇹🇿🇹🇩
🇹🇭🇨🇿🇹🇬🇹🇰🇹🇴🇹🇹🇹🇳🇹🇷🇹🇲🇹🇨
🇹🇻🇩🇪🇺🇬🇺🇦🇭🇺🇺🇾🇺🇸🇺🇿🇻🇺🇻🇦
🇻🇪🇻🇳🇧🇾🇪🇭🇼🇫🇿🇲🇿🇼🇦🇽🇦🇹🇹🇱
"""
}
