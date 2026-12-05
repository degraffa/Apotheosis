import com.evacipated.cardcrawl.modthespire.Loader;
import com.evacipated.cardcrawl.modthespire.ModInfo;
import com.evacipated.cardcrawl.modthespire.lib.SpireInsertLocator;
import java.io.File;
import java.lang.reflect.Constructor;
import java.util.Arrays;
import javassist.ClassPool;
import javassist.CtClass;
import javassist.CtMethod;

/**
 * build.sh's check of SurroundedFacingPatch against the CommunicationMod.jar it builds with: the
 * locators (javassist, as ModTheSpire runs them) refuse a missing or unpinned CommunicationMod, find
 * their anchors in the pinned one (CommandExecutor.java lines 236 and 303 in 1.2.1), and the inserts
 * compile there; and PortalGatePatch's editor against the game jar: getShrine's read of playtime
 * (the Secret Portal gate) is routed through PortalGatePatch.gate, exactly one edit; and SoulsReport's three
 * reflected fields exist in the game jar with their types. Usage: java
 * AnchorCheck GAME_JAR PATCH_CLASSES COMMUNICATION_MOD_JAR. Exit 1 on any failure.
 */
public class AnchorCheck {
  static int[] locate(String cls, CtMethod m) throws Exception {
    Constructor<?> c = Class.forName(cls).getDeclaredConstructor();
    c.setAccessible(true);
    return ((SpireInsertLocator) c.newInstance()).Locate(m);
  }

  static boolean refuses(String cls, CtMethod m) {
    try {
      locate(cls, m);
      return false;
    } catch (Exception e) {
      return true;
    }
  }

  public static void main(String[] a) throws Exception {
    ClassPool pool = new ClassPool(true);
    for (String jar : a) {
      pool.appendClassPath(jar);
    }
    CtClass ce = pool.get("communicationmod.CommandExecutor");
    CtMethod play = ce.getDeclaredMethod("executePlayCommand");
    CtMethod potion = ce.getDeclaredMethod("executePotionCommand");
    String p = "selfsts.bridge.SurroundedFacingPatch$Play$Locator";
    String q = "selfsts.bridge.SurroundedFacingPatch$Potion$Locator";
    Loader.MODINFOS = new ModInfo[0];
    boolean ok = refuses(p, play) && refuses(q, potion);
    ModInfo info = ModInfo.ReadModInfo(new File(a[2]));
    Loader.MODINFOS = new ModInfo[] {info};
    int[] pl = locate(p, play);
    int[] po = locate(q, potion);
    play.insertAt(pl[0], "{ selfsts.bridge.SurroundedFacingPatch.Play.Insert($1); }");
    potion.insertAt(po[0], "{ selfsts.bridge.SurroundedFacingPatch.Potion.Insert($1); }");
    System.out.println("facing patch: CommunicationMod " + info.ModVersion + ", play anchored at line "
        + Arrays.toString(pl) + ", potion use at " + Arrays.toString(po)
        + (ok ? "; refused without CommunicationMod" : "; NOT refused without CommunicationMod"));
    CtMethod shrine = pool.get("com.megacrit.cardcrawl.dungeons.AbstractDungeon").getDeclaredMethod("getShrine");
    selfsts.bridge.PortalGatePatch.Editor gate = new selfsts.bridge.PortalGatePatch.Editor();
    shrine.instrument(gate);
    boolean portal = gate.edits == 1;
    System.out.println("portal gate: getShrine's playtime reads routed through PortalGatePatch.gate: " + gate.edits
        + (portal ? "" : " (expected 1)"));
    // SoulsReport's reflection: the three private fields it reads, with their types, in this game jar.
    String[][] fields = {
      {"com.megacrit.cardcrawl.cards.SoulGroup", "souls", "java.util.ArrayList"},
      {"com.megacrit.cardcrawl.vfx.cardManip.ShowCardAndAddToDiscardEffect", "card", "com.megacrit.cardcrawl.cards.AbstractCard"},
      {"com.megacrit.cardcrawl.vfx.cardManip.ShowCardAndAddToDrawPileEffect", "card", "com.megacrit.cardcrawl.cards.AbstractCard"},
      {"com.megacrit.cardcrawl.vfx.cardManip.ExhaustCardEffect", "c", "com.megacrit.cardcrawl.cards.AbstractCard"}};
    boolean souls = true;
    for (String[] f : fields) {
      try {
        String type = pool.get(f[0]).getDeclaredField(f[1]).getType().getName();
        if (!type.equals(f[2])) {
          souls = false;
          System.out.println("souls report: " + f[0] + "." + f[1] + " is " + type + ", expected " + f[2]);
        }
      } catch (Exception e) {
        souls = false;
        System.out.println("souls report: no field " + f[0] + "." + f[1] + ": " + e);
      }
    }
    System.out.println("souls report: " + (souls ? "SoulGroup.souls and the three effects' card fields found" : "FAILED"));
    // The deck panel's reflection (HudOverlay.redrawIntents): AbstractMonster's four private methods that draw an
    // intent, each taking the batch alone.
    boolean intents = true;
    for (String name : selfsts.bridge.HudOverlay.intentMethods()) {
      try {
        CtMethod draw = pool.get("com.megacrit.cardcrawl.monsters.AbstractMonster").getDeclaredMethod(name);
        String sig = draw.getSignature();
        if (!sig.equals("(Lcom/badlogic/gdx/graphics/g2d/SpriteBatch;)V")) {
          intents = false;
          System.out.println("deck panel: AbstractMonster." + name + " is " + sig);
        }
      } catch (Exception e) {
        intents = false;
        System.out.println("deck panel: no AbstractMonster." + name + ": " + e);
      }
    }
    try {
      String type = pool.get("com.megacrit.cardcrawl.monsters.AbstractMonster")
          .getDeclaredField(selfsts.bridge.HudOverlay.intentAngleField()).getType().getName();
      if (!type.equals("float")) {
        intents = false;
        System.out.println("deck panel: AbstractMonster.intentAngle is " + type + ", expected float");
      }
    } catch (Exception e) {
      intents = false;
      System.out.println("deck panel: no AbstractMonster.intentAngle: " + e);
    }
    System.out.println("deck panel: " + (intents ? "AbstractMonster's four intent-drawing methods and intentAngle found" : "FAILED"));
    // HandOrderPatch's two methods of the hand selection screen: prep (every open runs it) and update.
    boolean order = true;
    for (String name : new String[] {"prep", "update"}) {
      try {
        String sig = pool.get("com.megacrit.cardcrawl.screens.select.HandCardSelectScreen").getDeclaredMethod(name).getSignature();
        if (!sig.equals("()V")) {
          order = false;
          System.out.println("hand order: HandCardSelectScreen." + name + " is " + sig);
        }
      } catch (Exception e) {
        order = false;
        System.out.println("hand order: no HandCardSelectScreen." + name + ": " + e);
      }
    }
    System.out.println("hand order: " + (order ? "HandCardSelectScreen's prep and update found" : "FAILED"));
    System.exit(ok && portal && souls && intents && order ? 0 : 1);
  }
}
