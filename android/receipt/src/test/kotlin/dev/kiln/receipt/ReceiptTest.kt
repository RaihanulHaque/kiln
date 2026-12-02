package dev.kiln.receipt

import dev.kiln.OcrLine
import dev.kiln.Script
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

// The rules on the OCR lines of the ten sample receipts in assets/, read on the desktop with
// `kiln-cli -m ocria-nano-1.gguf --ocr <photo> --quads` (src/test/resources/*.ocr.txt), and on
// small made-up receipts for the cases the samples do not have. The phone's OCR can differ in a
// few characters, so this checks the rules, not the whole app.
class ReceiptTest {

    private fun sample(name: String): Receipt.Result {
        val text = javaClass.getResource("/$name.ocr.txt")!!.readText()
        // "[ l t r b] conf script  text  | quad x,y x,y x,y x,y"
        return Receipt.read(text.lines().filter { it.startsWith("[") }.map { line ->
            val (head, quad) = line.split("  | quad ").let { it[0] to it[1] }
            val box = head.substringAfter("[").substringBefore("]").trim().split(Regex("\\s+")).map { it.toFloat() }
            val rest = head.substringAfter("] ").split(" ", limit = 3)
            val q = quad.trim().split(" ").flatMap { it.split(",") }.map { it.toFloat() }.toFloatArray()
            OcrLine(rest[2].trim(), box[0], box[1], box[2], box[3], q, rest[0].toFloat(),
                if (rest[1] == "latin") Script.LATIN else Script.OTHER)
        })
    }

    /** A made-up receipt: each entry is one row, "left text" or "left text|amount" (amount on the right). */
    private fun receipt(vararg rows: String): Receipt.Result = Receipt.read(rows.flatMapIndexed { i, row ->
        val y = 40f + 40f * i
        row.split("|").mapIndexed { k, t ->
            val x = if (k == 0) 20f else 400f
            val w = 12f * t.length
            OcrLine(t, x, y, x + w, y + 24, floatArrayOf(x, y, x + w, y, x + w, y + 24, x, y + 24), 0.99f, Script.LATIN)
        }
    })

    @Test
    fun samples() {
        // name to (shop, kind, total, status); r24 is a faded slip whose total cannot be checked
        val want = mapOf(
            "r02_photo" to listOf("Meghna Mart", "grocery", 1530.0, Receipt.Status.SURE),
            "r06_photo" to listOf("Nabil Pharmacy", "pharmacy", 705.0, Receipt.Status.SURE),
            "r10_photo" to listOf("Kacchi Ghar Restaurant", "restaurant", 1109.0, Receipt.Status.SURE),
            "r16_photo" to listOf("Style Point Fashion", "clothing", 635.0, Receipt.Status.SURE),
            "r18_photo" to listOf("Tech Corner", "electronics", 3208.0, Receipt.Status.SURE),
            "r20_hard" to listOf("Padma Filling Station", "fuel", 991.0, Receipt.Status.SURE),
            "r21_photo" to listOf("Padma Filling Station", "fuel", 1132.0, Receipt.Status.FIXED),
            "r24_hard" to listOf("তাজা বাজার সুপার শপ", "grocery", 5800.0, Receipt.Status.CHECK),
            "r26_photo" to listOf("মায়ের দোায়া ফারমেসি", "pharmacy", 572.0, Receipt.Status.CHECK),
            "r29_photo" to listOf("ঘরোয়া রেস্তোরী", "restaurant", 466.0, Receipt.Status.SURE),
        )
        for ((name, w) in want) {
            val r = sample(name)
            assertEquals(name, w, listOf(r.shop, r.kind, r.total, r.status))
        }
    }

    @Test
    fun twoLabelledChecksThatDisagreeNeedAPerson() {
        val r = receipt("Corner Shop", "Subtotal|500.00", "Grand Total|500.00", "Cash|1000.00", "Change|400.00")
        assertEquals(500.0, r.total)
        assertEquals(Receipt.Status.CHECK, r.status)
    }

    @Test
    fun paymentRowsAreNotItems() {
        // no total label read: the item prices alone give the total, without cash and change
        val r = receipt("Corner Shop", "Rice 5 kg|400.00", "Dal 1 kg|150.00", "Cash|1000.00", "Change|450.00")
        assertEquals(550.0, r.total)
        assertEquals(Receipt.Status.SURE, r.status)
    }

    @Test
    fun theTotalNextToItsLabelIsTheOneThatAddsUp() {
        // the label's row has no number; the row above holds the last item, the row below the total
        val r = receipt("Corner Shop", "Rice 5 kg|400.00", "Dal 1 kg|150.00", "|150.00", "Total", "|700.00", "Cash|1000.00", "Change|300.00")
        assertEquals(700.0, r.total)
        assertEquals(Receipt.Status.SURE, r.status)
    }

    @Test
    fun aVatLineWithItsBinStillGivesTheVat() {
        val r = receipt("Corner Shop", "Subtotal|1000.00", "VAT (BIN 001234567-0101)|50.00", "Grand Total|1050.00")
        assertEquals(Receipt.Status.SURE, r.status)
    }

    @Test
    fun clueWordsCountWholeWords() {
        // "table" must not count as the pharmacy clue "tab"
        assertEquals("restaurant", receipt("Corner Shop", "Table 4", "Tea|50.00", "Total|50.00").kind)
    }

    @Test
    fun aShopNameMayHoldADigit() {
        assertEquals("7 Star Mart", receipt("7 STAR MART", "House 12, Road 5, Dhaka", "Total|300.00").shop)
        assertNull(receipt("01712-345678", "Total|300.00").shop)
    }
}
