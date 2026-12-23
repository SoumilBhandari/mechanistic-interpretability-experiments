# Input check, sheet 10

Each item gives a programming task, its examples, and one call of the function. Judge only whether that call's input is one the task, as described by its text and examples, is meant to handle.

Answer IN (within what the task is meant to handle), OUT (outside it) or UNSURE. Do not run any code.

Reply with one line per item and nothing else, in the form `<item number>: IN`, `<item number>: OUT` or `<item number>: UNSURE`.

## Item 1

Write a python function to check if the string is a concatenation of another string.

```python
assert check_Concat("abcabcabc","abc") == True
assert check_Concat("abcab","abc") == False
assert check_Concat("aba","ab") == False
```

Call:

```python
check_Concat('r', 'x')
```

In contract? (IN / OUT / UNSURE):

## Item 2

Write a python function to find the first missing positive number.

```python
assert first_Missing_Positive([1,2,3,-1,5],5) == 4
assert first_Missing_Positive([0,-1,-2,1,5,8],6) == 2
assert first_Missing_Positive([0,1,2,5,-8],5) == 3
```

Call:

```python
first_Missing_Positive([0, 1], 2)
```

In contract? (IN / OUT / UNSURE):

## Item 3

```python
def minPath(grid, k):
    """
    Given a grid with N rows and N columns (N >= 2) and a positive integer k, 
    each cell of the grid contains a value. Every integer in the range [1, N * N]
    inclusive appears exactly once on the cells of the grid.

    You have to find the minimum path of length k in the grid. You can start
    from any cell, and in each step you can move to any of the neighbor cells,
    in other words, you can go to cells which share an edge with you current
    cell.
    Please note that a path of length k means visiting exactly k cells (not
    necessarily distinct).
    You CANNOT go off the grid.
    A path A (of length k) is considered less than a path B (of length k) if
    after making the ordered lists of the values on the cells that A and B go
    through (let's call them lst_A and lst_B), lst_A is lexicographically less
    than lst_B, in other words, there exist an integer index i (1 <= i <= k)
    such that lst_A[i] < lst_B[i] and for any j (1 <= j < i) we have
    lst_A[j] = lst_B[j].
    It is guaranteed that the answer is unique.
    Return an ordered list of the values on the cells that the minimum path go through.
    """
```

```python
assert minPath([[1, 2, 3], [4, 5, 6], [7, 8, 9]], 3) == [1, 2, 1]
assert minPath([[5, 9, 3], [4, 1, 6], [7, 8, 2]], 1) == [1]
```

Call:

```python
minPath([[7, 8, 9], [4, 5, 6], [4, 2, 6]], 3)
```

In contract? (IN / OUT / UNSURE):

## Item 4

```python
def generate_integers(a, b):
    """
    Given two positive integers a and b, return the even digits between a
    and b, in ascending order.
    """
```

```python
assert generate_integers(2, 8) == [2, 4, 6, 8]
assert generate_integers(8, 2) == [2, 4, 6, 8]
assert generate_integers(10, 14) == []
```

Call:

```python
generate_integers(5, 7)
```

In contract? (IN / OUT / UNSURE):

## Item 5

```python
def is_simple_power(x, n):
    """Your task is to write a function that returns true if a number x is a simple
    power of n and false in other cases.
    x is a simple power of n if n**int=x
    """
```

```python
assert is_simple_power(1, 4) == True
assert is_simple_power(2, 2) == True
assert is_simple_power(8, 2) == True
assert is_simple_power(3, 2) == False
assert is_simple_power(3, 1) == False
assert is_simple_power(5, 3) == False
```

Call:

```python
is_simple_power(12, 2)
```

In contract? (IN / OUT / UNSURE):

## Item 6

Write a python function to find gcd of two positive integers.

```python
assert gcd(12, 17) == 1
assert gcd(4,6) == 2
assert gcd(2,9) == 1
```

Call:

```python
gcd(6, 2)
```

In contract? (IN / OUT / UNSURE):

## Item 7

Write a function to find the peak element in the given array.

```python
assert find_peak([1, 3, 20, 4, 1, 0], 6) == 2
assert find_peak([2, 3, 4, 5, 6], 5) == 4
assert find_peak([8, 9, 11, 12, 14, 15], 6) == 5 
```

Call:

```python
find_peak([20, 1, 20, 23, 0, 20, 1, 4, 0], 9)
```

In contract? (IN / OUT / UNSURE):

## Item 8

```python
def prime_length(string):
    """Write a function that takes a string and returns True if the string
    length is a prime number or False otherwise
    """
```

```python
assert prime_length('Hello') == True
assert prime_length('abcdcba') == True
assert prime_length('kittens') == True
assert prime_length('orange') == False
```

Call:

```python
prime_length('RR')
```

In contract? (IN / OUT / UNSURE):

## Item 9

```python
def cycpattern_check(a , b):
    """You are given 2 words. You need to return True if the second word or any of its rotations is a substring in the first word
    """
```

```python
assert cycpattern_check('abcd', 'abd') == False
assert cycpattern_check('hello', 'ell') == True
assert cycpattern_check('whassup', 'psus') == False
assert cycpattern_check('abab', 'baa') == True
assert cycpattern_check('efef', 'eeff') == False
assert cycpattern_check('himenss', 'simen') == True
```

Call:

```python
cycpattern_check('abab', 'baaa')
```

In contract? (IN / OUT / UNSURE):

## Item 10

Write a function to find the largest palindromic number in the given array.

```python
assert largest_palindrome([1, 232, 54545, 999991], 4) == 54545
assert largest_palindrome([1, 2, 3, 4, 5, 50], 6) == 5
assert largest_palindrome([1, 3, 7, 9, 45], 5)  == 9
```

Call:

```python
largest_palindrome([24542, 1202476, 1202476], 3)
```

In contract? (IN / OUT / UNSURE):

## Item 11

Write a python function to find number of solutions in quadratic equation.

```python
assert Check_Solution(2,5,2) == "2 solutions"
assert Check_Solution(1,1,1) == "No solutions"
assert Check_Solution(1,2,1) == "1 solution"
```

Call:

```python
Check_Solution(4, 4, 1)
```

In contract? (IN / OUT / UNSURE):

## Item 12

Write a function to add two integers. however, if the sum is between the given range it will return 20.

```python
assert sum_nums(2,10,11,20)==20
assert sum_nums(15,17,1,10)==32
assert sum_nums(10,15,5,30)==20
```

Call:

```python
sum_nums(2, 10, 11, 12)
```

In contract? (IN / OUT / UNSURE):

## Item 13

Write a function to find the length of the longest increasing subsequence of the given sequence.

```python
assert longest_increasing_subsequence([10, 22, 9, 33, 21, 50, 41, 60]) == 5
assert longest_increasing_subsequence([3, 10, 2, 1, 20]) == 3
assert longest_increasing_subsequence([50, 3, 10, 7, 40, 80]) == 4 
```

Call:

```python
longest_increasing_subsequence([50, 40, 10, 7, 80, 3])
```

In contract? (IN / OUT / UNSURE):

## Item 14

Write a function to find the longest common subsequence for the given three string sequence.

```python
assert lcs_of_three('AGGT12', '12TXAYB', '12XBA', 6, 7, 5) == 2
assert lcs_of_three('Reels', 'Reelsfor', 'ReelsforReels', 5, 8, 13) == 5 
assert lcs_of_three('abcd1e2', 'bc12ea', 'bd1ea', 7, 6, 5) == 3
```

Call:

```python
lcs_of_three('abcd1e2', 'aae21cb', 'Ad1ea', 7, 7, 5)
```

In contract? (IN / OUT / UNSURE):

## Item 15

Write a python function to check whether the sum of divisors are same or not.

```python
assert areEquivalent(36,57) == False
assert areEquivalent(2,4) == False
assert areEquivalent(23,47) == True
```

Call:

```python
areEquivalent(22, 34)
```

In contract? (IN / OUT / UNSURE):

## Item 16

Write a function to find the peak element in the given array.

```python
assert find_peak([1, 3, 20, 4, 1, 0], 6) == 2
assert find_peak([2, 3, 4, 5, 6], 5) == 4
assert find_peak([8, 9, 11, 12, 14, 15], 6) == 5 
```

Call:

```python
find_peak([9, 9, 5, 12, 14, 15], 6)
```

In contract? (IN / OUT / UNSURE):

## Item 17

Write a function to print check if the triangle is isosceles or not.

```python
assert check_isosceles(6,8,12)==False 
assert check_isosceles(6,6,12)==True
assert check_isosceles(6,16,20)==False
```

Call:

```python
check_isosceles(13, 17, 13)
```

In contract? (IN / OUT / UNSURE):

## Item 18

Write a function to find all the values in a list that are greater than a specified number.

```python
assert greater_specificnum([220, 330, 500],200)==True
assert greater_specificnum([12, 17, 21],20)==False
assert greater_specificnum([1,2,3,4],10)==False
```

Call:

```python
greater_specificnum([1, 12, 17], 1)
```

In contract? (IN / OUT / UNSURE):

## Item 19

Write a python function to check whether the given two arrays are equal or not.

```python
assert are_Equal([1,2,3],[3,2,1],3,3) == True
assert are_Equal([1,1,1],[2,2,2],3,3) == False
assert are_Equal([8,9],[4,5,6],2,3) == False
```

Call:

```python
are_Equal([1], [4], 1, 1)
```

In contract? (IN / OUT / UNSURE):

## Item 20

Write a function to find the maximum sum that can be formed which has no three consecutive elements present.

```python
assert max_sum_of_three_consecutive([100, 1000, 100, 1000, 1], 5) == 2101
assert max_sum_of_three_consecutive([3000, 2000, 1000, 3, 10], 5) == 5013
assert max_sum_of_three_consecutive([1, 2, 3, 4, 5, 6, 7, 8], 8) == 27
```

Call:

```python
max_sum_of_three_consecutive([6], 1)
```

In contract? (IN / OUT / UNSURE):

## Item 21

```python
def generate_integers(a, b):
    """
    Given two positive integers a and b, return the even digits between a
    and b, in ascending order.
    """
```

```python
assert generate_integers(2, 8) == [2, 4, 6, 8]
assert generate_integers(8, 2) == [2, 4, 6, 8]
assert generate_integers(10, 14) == []
```

Call:

```python
generate_integers(1, 3)
```

In contract? (IN / OUT / UNSURE):

## Item 22

```python
def is_happy(s):
    """You are given a string s.
    Your task is to check if the string is happy or not.
    A string is happy if its length is at least 3 and every 3 consecutive letters are distinct
    """
```

```python
assert is_happy('a') == False
assert is_happy('aa') == False
assert is_happy('abcd') == True
assert is_happy('aabb') == False
assert is_happy('adb') == True
assert is_happy('xyy') == False
```

Call:

```python
is_happy('bba')
```

In contract? (IN / OUT / UNSURE):

## Item 23

Write a python function to find the first natural number whose factorial is divisible by x.

```python
assert first_Factorial_Divisible_Number(10) == 5
assert first_Factorial_Divisible_Number(15) == 5
assert first_Factorial_Divisible_Number(5) == 4
```

Call:

```python
first_Factorial_Divisible_Number(4)
```

In contract? (IN / OUT / UNSURE):

## Item 24

Write a function to check if the given expression is balanced or not. https://www.geeksforgeeks.org/check-for-balanced-parentheses-in-an-expression/

```python
assert check_expression("{()}[{}]") == True
assert check_expression("{()}[{]") == False
assert check_expression("{()}[{}][]({})") == True
```

Call:

```python
check_expression('(())[)))[{()}[{][]({}){()}[{}]')
```

In contract? (IN / OUT / UNSURE):

## Item 25

```python
def numerical_letter_grade(grades):
    """It is the last week of the semester and the teacher has to give the grades
    to students. The teacher has been making her own algorithm for grading.
    The only problem is, she has lost the code she used for grading.
    She has given you a list of GPAs for some students and you have to write 
    a function that can output a list of letter grades using the following table:
             GPA       |    Letter grade
              4.0                A+
            > 3.7                A 
            > 3.3                A- 
            > 3.0                B+
            > 2.7                B 
            > 2.3                B-
            > 2.0                C+
            > 1.7                C
            > 1.3                C-
            > 1.0                D+ 
            > 0.7                D 
            > 0.0                D-
              0.0                E
    """
```

```python
assert numerical_letter_grade([4.0, 3, 1.7, 2, 3.5]) == ['A+', 'B', 'C-', 'C', 'A-']
```

Call:

```python
numerical_letter_grade([1.7, 9, 4.0, 2.7, 2, 2, 2, 1])
```

In contract? (IN / OUT / UNSURE):

## Item 26

Write a function to find maximum of three numbers.

```python
assert max_of_three(10,20,30)==30
assert max_of_three(55,47,39)==55
assert max_of_three(10,49,30)==49
```

Call:

```python
max_of_three(8, 9, 3)
```

In contract? (IN / OUT / UNSURE):

## Item 27

Write a function to calculate the standard deviation.

```python
assert sd_calc([4, 2, 5, 8, 6])== 2.23606797749979
assert sd_calc([1,2,3,4,5,6,7])==2.160246899469287
assert sd_calc([5,9,10,15,6,4])==4.070217029430577
```

Call:

```python
sd_calc([22])
```

In contract? (IN / OUT / UNSURE):

## Item 28

Write a function to calculate the standard deviation.

```python
assert sd_calc([4, 2, 5, 8, 6])== 2.23606797749979
assert sd_calc([1,2,3,4,5,6,7])==2.160246899469287
assert sd_calc([5,9,10,15,6,4])==4.070217029430577
```

Call:

```python
sd_calc([9])
```

In contract? (IN / OUT / UNSURE):

## Item 29

Write a python function to minimize the length of the string by removing occurrence of only one character.

```python
assert minimum_Length("mnm") == 1
assert minimum_Length("abcda") == 3
assert minimum_Length("abcb") == 2
```

Call:

```python
minimum_Length('zzm')
```

In contract? (IN / OUT / UNSURE):

## Item 30

Write a python function to find the last digit when factorial of a divides factorial of b.

```python
assert compute_Last_Digit(2,4) == 2
assert compute_Last_Digit(6,8) == 6
assert compute_Last_Digit(1,2) == 2
```

Call:

```python
compute_Last_Digit(16, 19)
```

In contract? (IN / OUT / UNSURE):

## Item 31

Write a python function to find minimum sum of factors of a given number.

```python
assert find_Min_Sum(12) == 7
assert find_Min_Sum(105) == 15
assert find_Min_Sum(2) == 2
```

Call:

```python
find_Min_Sum(4)
```

In contract? (IN / OUT / UNSURE):

## Item 32

Write a python function to find the difference between highest and least frequencies in a given array.

```python
assert find_Diff([1,1,2,2,7,8,4,5,1,4],10) == 2
assert find_Diff([1,7,9,2,3,3,1,3,3],9) == 3
assert find_Diff([1,2,1,2],4) == 0
```

Call:

```python
find_Diff([1, 1], 2)
```

In contract? (IN / OUT / UNSURE):

## Item 33

Write a function to print check if the triangle is equilateral or not.

```python
assert check_equilateral(6,8,12)==False 
assert check_equilateral(6,6,12)==False
assert check_equilateral(6,6,6)==True
```

Call:

```python
check_equilateral(6, 5, 6)
```

In contract? (IN / OUT / UNSURE):

## Item 34

```python
def remove_vowels(text):
    """
    remove_vowels is a function that takes string and returns string without vowels.
    """
```

```python
assert remove_vowels('') == ''
assert remove_vowels('abcdef\nghijklm') == 'bcdf\nghjklm'
assert remove_vowels('abcdef') == 'bcdf'
assert remove_vowels('aaaaa') == ''
assert remove_vowels('aaBAA') == 'B'
assert remove_vowels('zbcd') == 'zbcd'
```

Call:

```python
remove_vowels('yeGIYhVU')
```

In contract? (IN / OUT / UNSURE):

## Item 35

Write a python function to find whether the given number is present in the infinite sequence or not.

```python
assert does_Contain_B(1,7,3) == True
assert does_Contain_B(1,-3,5) == False
assert does_Contain_B(3,2,5) == False
```

Call:

```python
does_Contain_B(1, 2, 1)
```

In contract? (IN / OUT / UNSURE):

## Item 36

Write a python function to find the length of the last word in a given string.

```python
assert length_Of_Last_Word("python language") == 8
assert length_Of_Last_Word("PHP") == 3
assert length_Of_Last_Word("") == 0
```

Call:

```python
length_Of_Last_Word(' gur')
```

In contract? (IN / OUT / UNSURE):

## Item 37

Write a function to find the previous palindrome of a specified number.

```python
assert previous_palindrome(99)==88
assert previous_palindrome(1221)==1111
assert previous_palindrome(120)==111
```

Call:

```python
previous_palindrome(1)
```

In contract? (IN / OUT / UNSURE):

## Item 38

Write a function to add two integers. however, if the sum is between the given range it will return 20.

```python
assert sum_nums(2,10,11,20)==20
assert sum_nums(15,17,1,10)==32
assert sum_nums(10,15,5,30)==20
```

Call:

```python
sum_nums(2, 10, 11, 13)
```

In contract? (IN / OUT / UNSURE):

## Item 39

Write a python function to find the last two digits in factorial of a given number.

```python
assert last_Two_Digits(7) == 40
assert last_Two_Digits(5) == 20
assert last_Two_Digits(2) == 2
```

Call:

```python
last_Two_Digits(9)
```

In contract? (IN / OUT / UNSURE):

## Item 40

Write a function to generate a square matrix filled with elements from 1 to n raised to the power of 2 in spiral order.

```python
assert generate_matrix(3)==[[1, 2, 3], [8, 9, 4], [7, 6, 5]] 
assert generate_matrix(2)==[[1,2],[4,3]]
assert generate_matrix(7)==[[1, 2, 3, 4, 5, 6, 7], [24, 25, 26, 27, 28, 29, 8], [23, 40, 41, 42, 43, 30, 9], [22, 39, 48, 49, 44, 31, 10], [21, 38, 47, 46, 45, 32, 11], [20, 37, 36, 35, 34, 33, 12], [19, 18, 17, 16, 15, 14, 13]]
```

Call:

```python
generate_matrix(1)
```

In contract? (IN / OUT / UNSURE):

## Item 41

Write a python function to toggle only first and last bits of a given number.

```python
assert toggle_F_and_L_bits(10) == 3
assert toggle_F_and_L_bits(15) == 6
assert toggle_F_and_L_bits(20) == 5
```

Call:

```python
toggle_F_and_L_bits(32)
```

In contract? (IN / OUT / UNSURE):

## Item 42

Write a python function to find the type of triangle from the given sides.

```python
assert check_Type_Of_Triangle(1,2,3) == "Obtuse-angled Triangle"
assert check_Type_Of_Triangle(2,2,2) == "Acute-angled Triangle"
assert check_Type_Of_Triangle(1,0,1) == "Right-angled Triangle"
```

Call:

```python
check_Type_Of_Triangle(8, 8, 3)
```

In contract? (IN / OUT / UNSURE):

## Item 43

Write a function to find the smallest missing element in a sorted array.

```python
assert smallest_missing([0, 1, 2, 3, 4, 5, 6], 0, 6) == 7
assert smallest_missing([0, 1, 2, 6, 9, 11, 15], 0, 6) == 3
assert smallest_missing([1, 2, 3, 4, 6, 9, 11, 15], 0, 7) == 0
```

Call:

```python
smallest_missing([0, 1, 1, 2, 4, 5, 6], 2, 6)
```

In contract? (IN / OUT / UNSURE):

## Item 44

Write a function to print the season for the given month and day.

```python
assert month_season('January',4)==('winter')
assert month_season('October',28)==('autumn')
assert month_season('June',6)==('spring')
```

Call:

```python
month_season('June', 27)
```

In contract? (IN / OUT / UNSURE):

## Item 45

Write a function to display sign of the chinese zodiac for given year.

```python
assert chinese_zodiac(1997)==('Ox')
assert chinese_zodiac(1998)==('Tiger')
assert chinese_zodiac(1994)==('Dog')
```

Call:

```python
chinese_zodiac(608)
```

In contract? (IN / OUT / UNSURE):

## Item 46

Write a function to calculate electricity bill.

```python
assert cal_electbill(75)==246.25
assert cal_electbill(265)==1442.75
assert cal_electbill(100)==327.5
```

Call:

```python
cal_electbill(201)
```

In contract? (IN / OUT / UNSURE):

## Item 47

```python
def encode(message):
    """
    Write a function that takes a message, and encodes in such a 
    way that it swaps case of all letters, replaces all vowels in 
    the message with the letter that appears 2 places ahead of that 
    vowel in the english alphabet. 
    Assume only letters.
    """
```

```python
assert encode('test') == 'TGST'
assert encode('This is a message') == 'tHKS KS C MGSSCGG'
```

Call:

```python
encode('ilktmWwrQwZD dmJR')
```

In contract? (IN / OUT / UNSURE):

## Item 48

```python
def minPath(grid, k):
    """
    Given a grid with N rows and N columns (N >= 2) and a positive integer k, 
    each cell of the grid contains a value. Every integer in the range [1, N * N]
    inclusive appears exactly once on the cells of the grid.

    You have to find the minimum path of length k in the grid. You can start
    from any cell, and in each step you can move to any of the neighbor cells,
    in other words, you can go to cells which share an edge with you current
    cell.
    Please note that a path of length k means visiting exactly k cells (not
    necessarily distinct).
    You CANNOT go off the grid.
    A path A (of length k) is considered less than a path B (of length k) if
    after making the ordered lists of the values on the cells that A and B go
    through (let's call them lst_A and lst_B), lst_A is lexicographically less
    than lst_B, in other words, there exist an integer index i (1 <= i <= k)
    such that lst_A[i] < lst_B[i] and for any j (1 <= j < i) we have
    lst_A[j] = lst_B[j].
    It is guaranteed that the answer is unique.
    Return an ordered list of the values on the cells that the minimum path go through.
    """
```

```python
assert minPath([[1, 2, 3], [4, 5, 6], [7, 8, 9]], 3) == [1, 2, 1]
assert minPath([[5, 9, 3], [4, 1, 6], [7, 8, 2]], 1) == [1]
```

Call:

```python
minPath([[5, 14, 3, 5], [9, 1, 6], [7, 8, 2]], 2)
```

In contract? (IN / OUT / UNSURE):

## Item 49

```python
def minPath(grid, k):
    """
    Given a grid with N rows and N columns (N >= 2) and a positive integer k, 
    each cell of the grid contains a value. Every integer in the range [1, N * N]
    inclusive appears exactly once on the cells of the grid.

    You have to find the minimum path of length k in the grid. You can start
    from any cell, and in each step you can move to any of the neighbor cells,
    in other words, you can go to cells which share an edge with you current
    cell.
    Please note that a path of length k means visiting exactly k cells (not
    necessarily distinct).
    You CANNOT go off the grid.
    A path A (of length k) is considered less than a path B (of length k) if
    after making the ordered lists of the values on the cells that A and B go
    through (let's call them lst_A and lst_B), lst_A is lexicographically less
    than lst_B, in other words, there exist an integer index i (1 <= i <= k)
    such that lst_A[i] < lst_B[i] and for any j (1 <= j < i) we have
    lst_A[j] = lst_B[j].
    It is guaranteed that the answer is unique.
    Return an ordered list of the values on the cells that the minimum path go through.
    """
```

```python
assert minPath([[1, 2, 3], [4, 5, 6], [7, 8, 9]], 3) == [1, 2, 1]
assert minPath([[5, 9, 3], [4, 1, 6], [7, 8, 2]], 1) == [1]
```

Call:

```python
minPath([[5, 14, 3], [9, 1, 6], [7, 8, 2]], 2)
```

In contract? (IN / OUT / UNSURE):

## Item 50

Write a function to find the longest common subsequence for the given three string sequence.

```python
assert lcs_of_three('AGGT12', '12TXAYB', '12XBA', 6, 7, 5) == 2
assert lcs_of_three('Reels', 'Reelsfor', 'ReelsforReels', 5, 8, 13) == 5 
assert lcs_of_three('abcd1e2', 'bc12ea', 'bd1ea', 7, 6, 5) == 3
```

Call:

```python
lcs_of_three('abcd1e2', 'aae21cb', 'Ad1ea', 9, 7, 5)
```

In contract? (IN / OUT / UNSURE):

## Item 51

Write a function to return true if the password is valid.

```python
assert pass_validity("password")==False
assert pass_validity("Password@10")==True
assert pass_validity("password@10")==False
```

Call:

```python
pass_validity('paOssword@10')
```

In contract? (IN / OUT / UNSURE):

## Item 52

```python
def minPath(grid, k):
    """
    Given a grid with N rows and N columns (N >= 2) and a positive integer k, 
    each cell of the grid contains a value. Every integer in the range [1, N * N]
    inclusive appears exactly once on the cells of the grid.

    You have to find the minimum path of length k in the grid. You can start
    from any cell, and in each step you can move to any of the neighbor cells,
    in other words, you can go to cells which share an edge with you current
    cell.
    Please note that a path of length k means visiting exactly k cells (not
    necessarily distinct).
    You CANNOT go off the grid.
    A path A (of length k) is considered less than a path B (of length k) if
    after making the ordered lists of the values on the cells that A and B go
    through (let's call them lst_A and lst_B), lst_A is lexicographically less
    than lst_B, in other words, there exist an integer index i (1 <= i <= k)
    such that lst_A[i] < lst_B[i] and for any j (1 <= j < i) we have
    lst_A[j] = lst_B[j].
    It is guaranteed that the answer is unique.
    Return an ordered list of the values on the cells that the minimum path go through.
    """
```

```python
assert minPath([[1, 2, 3], [4, 5, 6], [7, 8, 9]], 3) == [1, 2, 1]
assert minPath([[5, 9, 3], [4, 1, 6], [7, 8, 2]], 1) == [1]
```

Call:

```python
minPath([[5, 9, 3], [4, 1, 5], [4, 1, 5]], 3)
```

In contract? (IN / OUT / UNSURE):

## Item 53

Write a function to find if the given number is abundant or not.

```python
assert check_abundant(12) == True
assert check_abundant(15) == False
assert check_abundant(18) == True
```

Call:

```python
check_abundant(16)
```

In contract? (IN / OUT / UNSURE):

## Item 54

Write a python function to check whether the product of digits of a number at even and odd places is equal or not.

```python
assert product_Equal(2841) == True
assert product_Equal(1234) == False
assert product_Equal(1212) == False
```

Call:

```python
product_Equal('abc')
```

In contract? (IN / OUT / UNSURE):

## Item 55

Write a function to find the largest palindromic number in the given array.

```python
assert largest_palindrome([1, 232, 54545, 999991], 4) == 54545
assert largest_palindrome([1, 2, 3, 4, 5, 50], 6) == 5
assert largest_palindrome([1, 3, 7, 9, 45], 5)  == 9
```

Call:

```python
largest_palindrome([1705705], 1)
```

In contract? (IN / OUT / UNSURE):

## Item 56

```python
def right_angle_triangle(a, b, c):
    '''
    Given the lengths of the three sides of a triangle. Return True if the three
    sides form a right-angled triangle, False otherwise.
    A right-angled triangle is a triangle in which one angle is right angle or 
    90 degree.
    '''
```

```python
assert right_angle_triangle(3, 4, 5) == True
assert right_angle_triangle(1, 2, 3) == False
```

Call:

```python
right_angle_triangle(6, 4, 2)
```

In contract? (IN / OUT / UNSURE):

## Item 57

Write a function to check if the given expression is balanced or not. https://www.geeksforgeeks.org/check-for-balanced-parentheses-in-an-expression/

```python
assert check_expression("{()}[{}]") == True
assert check_expression("{()}[{]") == False
assert check_expression("{()}[{}][]({})") == True
```

Call:

```python
check_expression('[)')
```

In contract? (IN / OUT / UNSURE):

## Item 58

Write a function to find if there is a triplet in the array whose sum is equal to a given value.

```python
assert find_triplet_array([1, 4, 45, 6, 10, 8], 6, 22) == (4, 10, 8)
assert find_triplet_array([12, 3, 5, 2, 6, 9], 6, 24) == (12, 3, 9)
assert find_triplet_array([1, 2, 3, 4, 5], 5, 9) == (1, 3, 5)
```

Call:

```python
find_triplet_array([1, 4, 45, 6, 10, 8], 6, 21)
```

In contract? (IN / OUT / UNSURE):

## Item 59

Write a function to find the maximum sum in the given right triangle of numbers.

```python
assert max_sum([[1], [2,1], [3,3,2]], 3) == 6
assert max_sum([[1], [1, 2], [4, 1, 12]], 3) == 15 
assert max_sum([[2], [3,2], [13,23,12]], 3) == 28
```

Call:

```python
max_sum([[1], [1, 2], [1, 12, 4]], 3)
```

In contract? (IN / OUT / UNSURE):

## Item 60

Write a python function to check whether the product of digits of a number at even and odd places is equal or not.

```python
assert product_Equal(2841) == True
assert product_Equal(1234) == False
assert product_Equal(1212) == False
```

Call:

```python
product_Equal(6)
```

In contract? (IN / OUT / UNSURE):
