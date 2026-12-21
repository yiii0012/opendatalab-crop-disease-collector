from dataclasses import dataclass

UMN = "https://extension.umn.edu/"
UC = "https://ipm.ucanr.edu/"
VEG = UMN + "agriculture/specialty-crops/vegetable-farming/"
CORN = UMN + "agriculture/crop-production/corn/"
GARDEN = UMN + "garden-and-home/yard-and-garden/"
TREE = GARDEN + "gardening-in-minnesota/yard-and-garden-problems/"

CROPS = dict(zip(
    ("Apple", "Bell pepper", "Blueberry", "Corn", "Grape", "Peach", "Potato",
     "Raspberry", "Soybean", "Squash", "Strawberry", "Tomato"),
    ("苹果", "甜椒", "蓝莓", "玉米", "葡萄", "桃", "马铃薯",
     "树莓", "大豆", "南瓜", "草莓", "番茄"), strict=True,
))


@dataclass(frozen=True)
class Guide:
    name: str
    check: str
    steps: tuple[str, ...]
    source: str


EARLY = Guide("早疫病", "查看下层老叶是否先发病，褐斑内是否有同心轮纹。",
              ("减少泥水溅到叶片，改用根部浇水或滴灌。",
               "少量病叶可在叶片干燥时清理。季末清理病残体，并考虑与非茄科作物轮作。"),
              VEG + "disease-management/early-blight-in-tomato-and-potato")
LATE = Guide("晚疫病", "查看是否有迅速扩大的不规则暗褐斑，潮湿时叶背病斑边缘可能发白。",
             ("若病斑扩展快，尽快联系当地植保或农技人员复核。避免转移疑似病苗、块茎或病残体。",
              "检查邻近番茄和马铃薯，减少叶面打湿。按当地植保建议清理确认受害的植株。"),
             VEG + "disease-management/late-blight")
BACTERIAL = Guide("细菌性斑点病", "查看叶、果上是否有小斑点，早期斑可能呈水浸状。",
                  ("改用根部浇水。植株潮湿时避免修剪、采收或在植株间频繁操作。",
                   "工具在不同植株之间清洁。下次用健康种苗，考虑与非茄科作物轮作。"),
                  VEG + "disease-and-insect-management/bacterial-spot-of-tomato-and-pepper")

DISEASES = {
    "Apple rust": Guide("苹果锈病", "查看叶片是否有黄橙色斑点，拍摄叶背同一位置。",
                        ("观察病斑及落叶是否加重，检查附近苹果或海棠是否有类似症状。",
                         "少量叶斑可继续观察。反复发生时，向当地农技人员咨询适宜抗病品种。"),
                        TREE + "cedar-apple-rust"),
    "Apple scab": Guide("苹果黑星病", "查看叶片是否有橄榄绿至褐色斑，以及果面有无粗糙痂斑。",
                        ("清理落叶。适度修剪树冠、改善通风，避免灌水打湿叶片。",
                         "反复发病的果园可考虑抗病品种。"), TREE + "apple-scab"),
    "Bell pepper spot": BACTERIAL,
    "Corn gray leaf spot": Guide("玉米灰斑病", "查看下层叶片是否有被叶脉限制的长方形斑。",
                                ("分区记录发病叶位和范围，继续查看上层叶片是否受影响。",
                                 "结合当地农技建议选择抗病杂交种、轮作并管理作物残体。"),
                                CORN + "gray-leaf-spot-on-corn"),
    "Corn leaf blight": Guide("玉米叶枯病", "查看病斑形状和尺度。长梭形斑可与玉米大斑病对照。",
                             ("拍摄同株下层和上层叶片，记录发病是否向上发展。",
                              "结合当地鉴定结果选择抗病杂交种，并评估轮作和残体管理。"),
                             CORN + "northern-corn-leaf-blight"),
    "Corn rust": Guide("玉米锈病", "观察叶片正反面有无黄褐色至棕色突起。",
                       ("继续检查心叶及周围植株，记录病斑是否扩展。",
                        "避免喷灌长时间打湿叶面。发病偏重时咨询当地农技人员。"),
                       UC + "home-and-landscape/common-rust-on-corn/"),
    "Grape black rot": Guide("葡萄黑腐病", "查看有无褐色叶斑、黑色小点和干缩果粒。",
                             ("清理树上和地面干缩果，按当地建议处理病枝、病果。",
                              "适度修剪并保持架面通风，尽量避免灌溉打湿叶果。"),
                             GARDEN + "gardening-in-minnesota/growing-grapes-in-the-home-garden"),
    "Potato early blight": EARLY,
    "Potato late blight": LATE,
    "Squash powdery mildew": Guide("南瓜白粉病", "在老叶正反面和叶柄寻找白色粉状斑。",
                                  ("增加植株间通风，清除拥挤的杂草，连续记录新增病斑。",
                                   "下季考虑抗病品种。持续扩展时，请当地农技人员复核。"),
                                  VEG + "disease-management/powdery-mildew-of-cucurbits"),
    "Tomato Septoria leaf spot": Guide("番茄斑枯病", "查看下部老叶是否有多个圆形小斑及深色边缘。",
                                      ("早期可清理少量病叶并为植株搭架。覆盖土表可减少泥水飞溅。",
                                       "从根部浇水，季末清理病残体。大面积发病时请农技人员区分相似叶斑病。"),
                                      TREE + "tomato-leaf-spot-diseases"),
    "Tomato bacterial spot": BACTERIAL,
    "Tomato early blight": EARLY,
    "Tomato late blight": LATE,
    "Tomato mold": Guide("番茄叶霉病", "查看叶面浅黄斑对应的叶背是否有橄榄褐色霉层。",
                         ("在棚内增加通风、拉开间距并减少持续高湿，改用根部灌溉。",
                          "及时清理病残体，清洁支架和工具。下茬选择适宜抗病品种。"),
                         VEG + "disease-management/tomato-leaf-mold"),
    "Tomato yellow leaf curl virus": Guide(
        "番茄黄化曲叶病毒病", "检查新叶是否黄化、上卷，植株是否矮化，同时查看叶背粉虱。",
        ("标记疑似病株，避免转移种苗，请当地植保人员复核并指导病株处置。",
         "持续监测粉虱。棚室检查防虫网，下一茬优先使用健康种苗。"),
        UC + "agriculture/tomato/tomato-yellow-leaf-curl/"),
}

PEST_NAMES = {
    "rice leaf roller": "稻纵卷叶螟", "rice leaf caterpillar": "稻叶毛虫",
    "paddy stem maggot": "稻秆潜蝇", "asiatic rice borer": "二化螟",
    "yellow rice borer": "三化螟", "rice gall midge": "稻瘿蚊",
    "brown plant hopper": "褐飞虱", "white backed plant hopper": "白背飞虱",
    "small brown plant hopper": "灰飞虱", "rice water weevil": "稻水象甲",
    "rice leafhopper": "稻叶蝉", "grub": "蛴螬", "mole cricket": "蝼蛄",
    "wireworm": "金针虫", "black cutworm": "小地老虎", "large cutworm": "大地老虎",
    "yellow cutworm": "黄地老虎", "red spider": "红蜘蛛（叶螨）",
    "corn borer": "玉米螟", "army worm": "黏虫类", "aphids": "蚜虫",
    "peach borer": "桃蛀螟类", "english grain aphid": "麦长管蚜",
    "green bug": "麦二叉蚜", "bird cherry-oataphid": "禾谷缢管蚜",
    "wheat blossom midge": "小麦吸浆虫", "wheat sawfly": "小麦茎蜂类",
    "flea beetle": "跳甲类", "beet army worm": "甜菜夜蛾", "meadow moth": "草地螟",
    "alfalfa weevil": "苜蓿象甲", "locustoidea": "蝗虫类", "blister beetle": "芫菁类",
    "thrips": "蓟马", "pieris canidia": "东方菜粉蝶", "apolygus lucorum": "绿盲蝽",
    "limacodidae": "刺蛾科", "viteus vitifoliae": "葡萄根瘤蚜",
    "colomerus vitis": "葡萄瘿螨", "pseudococcus comstocki kuwana": "康氏粉蚧",
    "lycorma delicatula": "斑衣蜡蝉", "cicadella viridis": "大青叶蝉",
    "miridae": "盲蝽科", "trialeurodes vaporariorum": "温室白粉虱",
    "papilio xuthus": "柑橘凤蝶", "panonchus citri mcgregor": "柑橘全爪螨",
    "icerya purchasi maskell": "吹绵蚧", "unaspis yanonensis": "矢尖蚧",
    "ceroplastes rubens": "红蜡蚧", "aleurocanthus spiniferus": "黑刺粉虱",
    "dacus dorsalis(hendel)": "橘小实蝇", "prodenia litura": "斜纹夜蛾",
    "phyllocnistis citrella stainton": "柑橘潜叶蛾", "scirtothrips dorsalis hood": "茶黄蓟马",
    "cicadellidae": "叶蝉科",
}


def disease_name(label: str) -> str:
    if label.endswith(" healthy"):
        return f"{CROPS.get(label[:-8], label[:-8])}健康叶片"
    guide = DISEASES.get(label)
    if guide:
        crop = next(name for name in CROPS if label.startswith(name + " "))
        return guide.name if guide.name.startswith(CROPS[crop]) else CROPS[crop] + guide.name
    return label


def pest_name(label: str) -> str:
    return PEST_NAMES.get(label.strip().lower(), label)


def pest_guide(label: str) -> Guide:
    name = pest_name(label)
    if "蚜" in name and name != "葡萄根瘤蚜":
        return Guide(name, "检查嫩梢和叶背是否有成群小虫、蜜露、蜕皮或卷叶。",
                     ("记录虫群范围。少量且植株耐受时，可用清水冲掉可见蚜虫。",
                      "观察瓢虫等天敌及虫口变化；持续增加时咨询当地农技人员。"),
                     UC + "home-and-landscape/aphids/")
    if "白粉虱" in name or "黑刺粉虱" in name:
        return Guide(name, "翻看叶背，检查虫体与蜜露，记录摇动植株时是否有小飞虫。",
                     ("用黄板监测成虫。少量严重受害叶可清理，注意保留正常叶片。",
                      "检查新进苗和棚室防虫网。虫口持续增长时请当地农技人员复核。"),
                     UC + "home-and-landscape/whiteflies/")
    if "蓟马" in name:
        return Guide(name, "检查花、嫩叶与嫩梢，观察银白擦痕及黑色小点。",
                     ("在白纸上轻拍花叶以确认虫体，记录受害株数和范围。",
                      "小面积及时清理明显受害残体，保护天敌。扩大时请当地农技人员复核种类。"),
                     UC + "home-and-landscape/thrips/")
    if name == "红蜘蛛（叶螨）":
        return Guide(name, "用放大镜查看叶背是否有活动螨体和细网。",
                     ("检查多株并记录分布，避免植株缺水和周围扬尘。",
                      "少量且植株耐受时，可冲洗叶背并观察虫量变化。"),
                     UC + "home-and-landscape/spider-mites/")
    if name in ("玉米螟", "黏虫类", "甜菜夜蛾", "斜纹夜蛾"):
        return Guide(name, "查看心叶、茎或相邻叶片，找虫体、新鲜取食痕和虫粪。",
                     ("沿地块分点巡查，记录受害株数、所在部位和幼虫大小。",
                      "少量可见幼虫可人工清除。成片受害时交由当地农技人员判定虫种和处置时机。"),
                     UC + "agriculture/corn/general-pests-planting-to-fifth-leaf-stage/")
    return Guide(name, "补拍虫体背面、侧面和受害部位，记下作物、地点和受害范围。",
                 ("检查多株是否有活虫或新增损伤，注意同时观察天敌。",
                  "把照片和记录交给当地农技或植保人员，核实虫种后按当地指导处理。"),
                 UC + "agriculture/")
